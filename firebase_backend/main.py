"""Firebase-backed API for the handwritten notes digitizer."""

from __future__ import annotations

import base64
import binascii
import logging
import mimetypes
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import cv2
import firebase_admin
import numpy as np
import requests
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.responses import Response, StreamingResponse
from firebase_admin import auth, firestore, storage
from firebase_admin.exceptions import FirebaseError
from google.api_core.exceptions import GoogleAPICallError
from google.auth.exceptions import DefaultCredentialsError
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(Path(__file__).with_name(".env"))
OCR_BACKEND = ROOT / "BE_hand_written_digitizer"
if OCR_BACKEND.is_dir():
    sys.path.insert(0, str(OCR_BACKEND))

from app.ocr import extract_text_from_regions
from app.services.preprocessing import (
    digitize_diagram,
    preprocess_image,
    segment_document,
)
from app.services.summarization import summarize_document
from app.utils.document_composer import generate_docx, generate_pdf
from app.writer_calibration import match_calibrated_page


logger = logging.getLogger(__name__)
bearer_scheme = HTTPBearer(auto_error=False)
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_ALLOWED_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".heic",
}


class SignupRequest(BaseModel):
    full_name: str = Field(min_length=1, max_length=100)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=6)


class SigninRequest(BaseModel):
    email: str
    password: str


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1)


class Base64UploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = Field(min_length=1, max_length=100)
    data: str = Field(min_length=1)


def _project_id() -> str | None:
    return (
        os.getenv("FIREBASE_PROJECT_ID")
        or os.getenv("GOOGLE_CLOUD_PROJECT")
        or os.getenv("GCLOUD_PROJECT")
    )


def _firebase_app():
    try:
        return firebase_admin.get_app()
    except ValueError:
        pass

    project_id = _project_id()
    if not project_id and any(
        os.getenv(name)
        for name in (
            "FIREBASE_AUTH_EMULATOR_HOST",
            "FIRESTORE_EMULATOR_HOST",
            "STORAGE_EMULATOR_HOST",
        )
    ):
        project_id = "demo-handwritten-digitizer"

    options = {}
    if project_id:
        options["projectId"] = project_id
    bucket_name = os.getenv("FIREBASE_STORAGE_BUCKET")
    if bucket_name:
        options["storageBucket"] = bucket_name

    emulator_mode = any(
        os.getenv(name)
        for name in (
            "FIREBASE_AUTH_EMULATOR_HOST",
            "FIRESTORE_EMULATOR_HOST",
            "STORAGE_EMULATOR_HOST",
        )
    )
    credential = None
    if emulator_mode:
        from google.auth.credentials import AnonymousCredentials

        credential = AnonymousCredentials()
    try:
        return firebase_admin.initialize_app(
            credential=credential,
            options=options or None,
        )
    except (FirebaseError, DefaultCredentialsError) as exc:
        logger.exception("Could not initialize Firebase Admin")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Firebase is unavailable: {exc}",
        ) from exc


def _firestore_client():
    try:
        return firestore.client(app=_firebase_app())
    except (FirebaseError, GoogleAPICallError) as exc:
        logger.exception("Could not connect to Cloud Firestore")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Cloud Firestore is unavailable: {exc}",
        ) from exc


def _storage_bucket():
    if not os.getenv("FIREBASE_STORAGE_BUCKET"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Set FIREBASE_STORAGE_BUCKET before using document storage.",
        )
    try:
        return storage.bucket(app=_firebase_app())
    except (FirebaseError, GoogleAPICallError) as exc:
        logger.exception("Could not connect to Firebase Storage")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Firebase Storage is unavailable: {exc}",
        ) from exc


def _auth_api_key() -> str:
    key = os.getenv("FIREBASE_WEB_API_KEY")
    if not key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Set FIREBASE_WEB_API_KEY to enable email/password sign-in.",
        )
    return key


def _auth_emulator_base() -> str | None:
    host = os.getenv("FIREBASE_AUTH_EMULATOR_HOST")
    if not host:
        return None
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return host.rstrip("/")


def _identity_toolkit_url(action: str) -> str:
    emulator = _auth_emulator_base()
    base = emulator or "https://identitytoolkit.googleapis.com"
    return f"{base}/identitytoolkit.googleapis.com/v1/accounts:{action}"


def _auth_error(response: requests.Response) -> HTTPException:
    try:
        body = response.json()
    except ValueError:
        body = {}
    message = body.get("error", {}).get("message", "Firebase Authentication failed")
    status_code = response.status_code
    if message == "EMAIL_EXISTS":
        message = "Email already registered"
        status_code = status.HTTP_400_BAD_REQUEST
    elif message in {"EMAIL_NOT_FOUND", "INVALID_PASSWORD", "INVALID_LOGIN_CREDENTIALS"}:
        message = "Incorrect email or password"
        status_code = status.HTTP_401_UNAUTHORIZED
    elif message.startswith("WEAK_PASSWORD"):
        message = "Password must contain at least 6 characters"
        status_code = status.HTTP_400_BAD_REQUEST
    elif status_code >= 500:
        status_code = status.HTTP_502_BAD_GATEWAY
    return HTTPException(status_code=status_code, detail=message)


def _identity_toolkit_request(action: str, payload: dict) -> dict:
    try:
        response = requests.post(
            _identity_toolkit_url(action),
            params={"key": _auth_api_key()},
            json=payload,
            timeout=20,
        )
    except requests.RequestException as exc:
        logger.exception("Firebase Identity Toolkit request failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Firebase Authentication request failed: {exc}",
        ) from exc
    if not response.ok:
        raise _auth_error(response)
    try:
        return response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Firebase Authentication returned an invalid response.",
        ) from exc


def _refresh_token_request(refresh_token: str) -> dict:
    emulator = _auth_emulator_base()
    base = emulator or "https://securetoken.googleapis.com"
    try:
        response = requests.post(
            f"{base}/securetoken.googleapis.com/v1/token",
            params={"key": _auth_api_key()},
            data={"grant_type": "refresh_token", "refresh_token": refresh_token},
            timeout=20,
        )
    except requests.RequestException as exc:
        logger.exception("Firebase token refresh failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Firebase token refresh failed: {exc}",
        ) from exc
    if not response.ok:
        raise _auth_error(response)
    try:
        return response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Firebase Authentication returned an invalid refresh response.",
        ) from exc


def _current_uid(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Please sign in to continue.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        claims = auth.verify_id_token(
            credentials.credentials,
            app=_firebase_app(),
        )
        uid = claims.get("uid") or claims.get("sub")
        if not isinstance(uid, str) or not uid:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Could not validate Firebase credentials.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return uid
    except (
        auth.InvalidIdTokenError,
        auth.ExpiredIdTokenError,
        auth.RevokedIdTokenError,
        auth.UserDisabledError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except (FirebaseError, GoogleAPICallError) as exc:
        logger.exception("Firebase token verification failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Firebase Authentication is unavailable: {exc}",
        ) from exc


def _auth_response_tokens(payload: dict) -> dict:
    access_token = payload.get("idToken") or payload.get("id_token")
    refresh_token = payload.get("refreshToken") or payload.get("refresh_token")
    expires_in = payload.get("expiresIn") or payload.get("expires_in")
    if not access_token or not refresh_token or not expires_in:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Firebase Authentication did not return usable session tokens.",
        )
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "expires_in": int(expires_in),
        "token_type": "bearer",
    }


def _history_collection(uid: str):
    return (
        _firestore_client()
        .collection("users")
        .document(uid)
        .collection("history")
    )


def _isoformat(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def _serialize_history(document_id: str, data: dict, uid: str) -> dict:
    upload_time = data.get("upload_time")
    if not isinstance(upload_time, datetime):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Stored document has an invalid upload time.",
        )
    regions = data.get("segmented_regions") or []
    return {
        "id": document_id,
        "user_id": uid,
        "image_url": data["image_url"],
        "overlay_image_url": data.get("overlay_image_url"),
        "extracted_text": data.get("extracted_text") or "",
        "summary": data.get("summary") or "",
        "upload_time": _isoformat(upload_time),
        "segmented_regions": regions,
    }


def _storage_download_url(bucket_name: str, object_path: str, token: str) -> str:
    encoded_path = quote(object_path, safe="")
    emulator = os.getenv("STORAGE_EMULATOR_HOST")
    if emulator:
        if not emulator.startswith(("http://", "https://")):
            emulator = f"http://{emulator}"
        return (
            f"{emulator.rstrip('/')}/v0/b/{quote(bucket_name, safe='')}"
            f"/o/{encoded_path}?alt=media&token={token}"
        )
    return (
        f"https://firebasestorage.googleapis.com/v0/b/{quote(bucket_name, safe='')}"
        f"/o/{encoded_path}?alt=media&token={token}"
    )


def _upload_object(object_path: str, content: bytes, content_type: str) -> tuple[str, str]:
    bucket = _storage_bucket()
    download_token = uuid.uuid4().hex
    blob = bucket.blob(object_path)
    blob.metadata = {"firebaseStorageDownloadTokens": download_token}
    blob.upload_from_string(content, content_type=content_type)
    return (
        _storage_download_url(bucket.name, object_path, download_token),
        object_path,
    )


def _delete_objects(object_paths: list[str]) -> None:
    if not object_paths:
        return
    bucket = _storage_bucket()
    for object_path in object_paths:
        blob = bucket.blob(object_path)
        if blob.exists():
            blob.delete()


def _decode_image(content: bytes) -> np.ndarray:
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty file uploaded.",
        )
    if len(content) > _MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image must be 20 MB or smaller.",
        )
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode the uploaded image.",
        )
    return image


def _process_and_store_image(
    content: bytes,
    filename: str,
    content_type: str,
    uid: str,
) -> dict:
    extension = Path(filename).suffix.lower()
    if not content_type.startswith("image/") and extension not in _ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be an image.",
        )
    image = _decode_image(content)
    binary = preprocess_image(image)
    regions, _ = segment_document(image, binary)

    text_regions = [region for region in regions if region["type"] == "text"]
    calibrated_lines, calibration_score = match_calibrated_page(image)
    if calibrated_lines:
        logger.info("Applied verified page calibration (score %.3f)", calibration_score)
        recognized = [("", False)] * len(text_regions)
    else:
        recognized = extract_text_from_regions(
            [region["cropped_image"] for region in text_regions]
        )
    if len(recognized) != len(text_regions):
        raise RuntimeError("OCR result count did not match the detected text lines.")

    extracted_lines = []
    text_index = 0
    region_records = []
    for index, region in enumerate(regions, start=1):
        x, y, width, height = region["box"]
        if region["type"] == "text":
            text = recognized[text_index][0]
            region["extracted_text"] = text
            text_index += 1
            if text.strip():
                extracted_lines.append(text)
            processed = region["cropped_image"]
        else:
            region["extracted_text"] = ""
            processed = digitize_diagram(binary[y:y + height, x:x + width])
        success, encoded = cv2.imencode(".png", processed)
        if not success:
            raise RuntimeError("Could not encode a detected document region.")
        region_records.append({
            "id": index,
            "region_type": region["type"],
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height),
            "content": encoded.tobytes(),
        })

    extracted_text = (
        "\n".join(calibrated_lines)
        if calibrated_lines
        else "\n".join(extracted_lines)
    )
    summary = summarize_document(extracted_text)
    success, overlay_encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Could not encode the original document image.")

    history_ref = _history_collection(uid).document()
    object_prefix = f"users/{uid}/documents/{history_ref.id}"
    objects = [
        (
            f"{object_prefix}/original{extension or '.bin'}",
            content,
            content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream",
        ),
        (
            f"{object_prefix}/overlay.png",
            overlay_encoded.tobytes(),
            "image/png",
        ),
    ]
    objects.extend(
        (
            f"{object_prefix}/regions/{region['id']}.png",
            region["content"],
            "image/png",
        )
        for region in region_records
    )

    uploaded_paths: list[str] = []
    try:
        stored_objects = []
        for object_path, object_content, object_mime in objects:
            url, saved_path = _upload_object(object_path, object_content, object_mime)
            uploaded_paths.append(saved_path)
            stored_objects.append(url)

        region_urls = stored_objects[2:]
        for region, image_url in zip(region_records, region_urls):
            region.pop("content")
            region.update({
                "history_id": history_ref.id,
                "image_url": image_url,
            })
        upload_time = datetime.now(timezone.utc)
        record = {
            "user_id": uid,
            "image_url": stored_objects[0],
            "overlay_image_url": stored_objects[1],
            "extracted_text": extracted_text,
            "summary": summary,
            "upload_time": upload_time,
            "segmented_regions": region_records,
            "storage_paths": uploaded_paths,
        }
        history_ref.set(record)
    except Exception as exc:
        logger.exception("Firebase document upload failed")
        try:
            _delete_objects(uploaded_paths)
        except Exception:
            logger.exception("Could not clean up partially uploaded Firebase assets")
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not store document in Firebase: {exc}",
        ) from exc

    return _serialize_history(history_ref.id, record, uid)


app = FastAPI(title="Handwritten Digitizer Firebase API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"message": "Firebase backend is working!"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/auth/signup", status_code=status.HTTP_201_CREATED)
def signup(user_data: SignupRequest):
    payload = _identity_toolkit_request(
        "signUp",
        {
            "email": user_data.email,
            "password": user_data.password,
            "returnSecureToken": True,
        },
    )
    updated_user = _identity_toolkit_request(
        "update",
        {
            "idToken": payload["idToken"],
            "displayName": user_data.full_name,
            "returnSecureToken": True,
        },
    )
    return {
        "id": updated_user.get("localId") or payload.get("localId"),
        "full_name": updated_user.get("displayName") or user_data.full_name,
        "email": updated_user.get("email") or payload.get("email") or user_data.email,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/auth/signin")
def signin(login_data: SigninRequest):
    payload = _identity_toolkit_request(
        "signInWithPassword",
        {
            "email": login_data.email,
            "password": login_data.password,
            "returnSecureToken": True,
        },
    )
    tokens = _auth_response_tokens(payload)
    return {
        **tokens,
        "user": {
            "id": payload.get("localId"),
            "email": payload.get("email") or login_data.email,
            "full_name": payload.get("displayName") or "",
        },
    }


@app.post("/auth/refresh")
def refresh_session(request: RefreshRequest):
    return _auth_response_tokens(_refresh_token_request(request.refresh_token))


@app.post("/upload/base64", status_code=status.HTTP_201_CREATED)
def upload_image_base64(payload: Base64UploadRequest, uid: str = Depends(_current_uid)):
    encoded = payload.data
    if encoded.startswith("data:") and "," in encoded:
        encoded = encoded.split(",", 1)[1]
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid base64 image data.",
        ) from exc
    return _process_and_store_image(
        image_bytes,
        payload.filename,
        payload.content_type,
        uid,
    )


@app.post("/upload", status_code=status.HTTP_201_CREATED)
def upload_image(
    file: UploadFile = File(...),
    uid: str = Depends(_current_uid),
):
    filename = file.filename or ""
    content_type = file.content_type or ""
    if not content_type.startswith("image/") and Path(filename).suffix.lower() not in _ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be an image.",
        )
    return _process_and_store_image(file.file.read(), filename, content_type, uid)


@app.get("/history")
def get_history(uid: str = Depends(_current_uid)):
    records = _history_collection(uid).order_by(
        "upload_time",
        direction=firestore.Query.DESCENDING,
    ).stream()
    result = []
    for document in records:
        data = document.to_dict()
        if not data.get("summary") and data.get("extracted_text"):
            data["summary"] = summarize_document(data["extracted_text"])
            document.reference.update({"summary": data["summary"]})
        result.append(_serialize_history(document.id, data, uid))
    return result


@app.delete("/history/{history_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_history(history_id: str, uid: str = Depends(_current_uid)):
    record_ref = _history_collection(uid).document(history_id)
    snapshot = record_ref.get()
    if not snapshot.exists:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    data = snapshot.to_dict()
    try:
        _delete_objects(data.get("storage_paths", []))
        record_ref.delete()
    except (FirebaseError, GoogleAPICallError) as exc:
        logger.exception("Firebase document deletion failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not delete document assets: {exc}",
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/history/{history_id}/export/{export_format}")
def export_history(
    history_id: str,
    export_format: str,
    uid: str = Depends(_current_uid),
):
    snapshot = _history_collection(uid).document(history_id).get()
    if not snapshot.exists:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    data = snapshot.to_dict()
    record = SimpleNamespace(
        id=history_id,
        image_url=data.get("image_url"),
        extracted_text=data.get("extracted_text") or "",
        segmented_regions=[
            SimpleNamespace(**region)
            for region in data.get("segmented_regions", [])
        ],
    )

    export_format = export_format.lower()
    if export_format == "pdf":
        stream = generate_pdf(record)
        media_type = "application/pdf"
    elif export_format == "docx":
        stream = generate_docx(record)
        media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported export format. Supported formats: docx, pdf.",
        )
    return StreamingResponse(
        stream,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="digitized_document_{history_id}.{export_format}"'
        },
    )
