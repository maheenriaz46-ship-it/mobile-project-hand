import base64
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from firebase_backend import main


class FirebaseBackendContractTests(unittest.TestCase):
    def test_signup_creates_account_and_sets_display_name(self):
        created_user = {
            "localId": "firebase-user-id",
            "idToken": "temporary-token",
            "email": "user@example.com",
        }
        updated_user = {
            "localId": "firebase-user-id",
            "displayName": "Test User",
            "email": "user@example.com",
        }
        with patch.object(
            main,
            "_identity_toolkit_request",
            side_effect=[created_user, updated_user],
        ) as request:
            result = main.signup(
                main.SignupRequest(
                    full_name="Test User",
                    email="user@example.com",
                    password="password123",
                )
            )

        self.assertEqual(result["id"], "firebase-user-id")
        self.assertEqual(result["full_name"], "Test User")
        self.assertEqual(request.call_args_list[0].args[0], "signUp")
        self.assertEqual(request.call_args_list[1].args[0], "update")

    def test_signin_returns_firebase_tokens_and_existing_user_shape(self):
        response = {
            "idToken": "id-token",
            "refreshToken": "refresh-token",
            "expiresIn": "3600",
            "localId": "firebase-user-id",
            "email": "user@example.com",
            "displayName": "Test User",
        }
        with patch.object(main, "_identity_toolkit_request", return_value=response):
            result = main.signin(
                main.SigninRequest(
                    email="user@example.com",
                    password="password123",
                )
            )

        self.assertEqual(result["access_token"], "id-token")
        self.assertEqual(result["refresh_token"], "refresh-token")
        self.assertEqual(result["expires_in"], 3600)
        self.assertEqual(
            result["user"],
            {
                "id": "firebase-user-id",
                "email": "user@example.com",
                "full_name": "Test User",
            },
        )

    def test_history_response_keeps_flutter_api_fields(self):
        upload_time = datetime(2026, 1, 2, tzinfo=timezone.utc)
        result = main._serialize_history(
            "record-id",
            {
                "image_url": "https://example.test/original.png",
                "overlay_image_url": "https://example.test/overlay.png",
                "extracted_text": "Recognized note",
                "summary": "Note summary",
                "upload_time": upload_time,
                "segmented_regions": [{"id": 1, "history_id": "record-id"}],
            },
            "user-id",
        )

        self.assertEqual(result["id"], "record-id")
        self.assertEqual(result["user_id"], "user-id")
        self.assertEqual(result["extracted_text"], "Recognized note")
        self.assertEqual(result["upload_time"], "2026-01-02T00:00:00+00:00")
        self.assertEqual(result["segmented_regions"][0]["history_id"], "record-id")

    def test_base64_upload_uses_authenticated_user_and_existing_response(self):
        from fastapi.testclient import TestClient

        client = TestClient(main.app)
        main.app.dependency_overrides[main._current_uid] = lambda: "firebase-user-id"
        image_bytes = b"small-image-payload"
        try:
            with patch.object(
                main,
                "_process_and_store_image",
                return_value={"id": "record-id"},
            ) as process:
                response = client.post(
                    "/upload/base64",
                    headers={"Authorization": "Bearer test-id-token"},
                    json={
                        "filename": "note.png",
                        "content_type": "image/png",
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    },
                )
        finally:
            main.app.dependency_overrides.pop(main._current_uid, None)

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json(), {"id": "record-id"})
        process.assert_called_once_with(
            image_bytes,
            "note.png",
            "image/png",
            "firebase-user-id",
        )

    def test_history_rejects_requests_without_firebase_token(self):
        from fastapi.testclient import TestClient

        response = TestClient(main.app).get("/history")

        self.assertEqual(response.status_code, 401)

    def test_upload_processes_and_persists_text_and_diagram_regions(self):
        image = main.np.zeros((30, 40, 3), dtype=main.np.uint8)
        binary = main.np.zeros((30, 40), dtype=main.np.uint8)
        text_region = {
            "type": "text",
            "box": (2, 3, 20, 10),
            "cropped_image": image[:10, :20],
        }
        diagram_region = {
            "type": "diagram",
            "box": (22, 3, 15, 15),
            "cropped_image": image[:15, :15],
        }

        class FakeHistoryReference:
            id = "record-id"

            def set(self, value):
                self.value = value

        class FakeHistoryCollection:
            def document(self):
                self.reference = FakeHistoryReference()
                return self.reference

        history_collection = FakeHistoryCollection()
        stored_paths = iter(("original", "overlay", "text-region", "diagram-region"))
        with (
            patch.object(main, "_decode_image", return_value=image),
            patch.object(main, "preprocess_image", return_value=binary),
            patch.object(
                main,
                "segment_document",
                return_value=([text_region, diagram_region], image),
            ),
            patch.object(main, "match_calibrated_page", return_value=([], 0.0)),
            patch.object(main, "digitize_diagram", return_value=binary[:15, :15]),
            patch.object(
                main,
                "extract_text_from_regions",
                return_value=[("Recognized text", False)],
            ),
            patch.object(main, "_history_collection", return_value=history_collection),
            patch.object(
                main,
                "_upload_object",
                side_effect=lambda path, content, mime: (
                    f"https://example.test/{next(stored_paths)}",
                    path,
                ),
            ),
        ):
            result = main._process_and_store_image(
                b"image-bytes",
                "note.png",
                "image/png",
                "firebase-user-id",
            )

        record = history_collection.reference.value
        self.assertEqual(result["id"], "record-id")
        self.assertEqual(result["extracted_text"], "Recognized text")
        self.assertEqual(len(result["segmented_regions"]), 2)
        self.assertEqual(result["segmented_regions"][0]["history_id"], "record-id")
        self.assertEqual(record["storage_paths"], [
            "users/firebase-user-id/documents/record-id/original.png",
            "users/firebase-user-id/documents/record-id/overlay.png",
            "users/firebase-user-id/documents/record-id/regions/1.png",
            "users/firebase-user-id/documents/record-id/regions/2.png",
        ])

    def test_delete_removes_user_document_assets_before_record(self):
        class Snapshot:
            exists = True

            def to_dict(self):
                return {"storage_paths": ["user-image.png"]}

        class FakeHistoryReference:
            deleted = False

            def get(self):
                return Snapshot()

            def delete(self):
                self.deleted = True

        class FakeHistoryCollection:
            def document(self, _document_id):
                self.reference = FakeHistoryReference()
                return self.reference

        collection = FakeHistoryCollection()
        with (
            patch.object(main, "_history_collection", return_value=collection),
            patch.object(main, "_delete_objects") as delete_objects,
        ):
            response = main.delete_history("record-id", "firebase-user-id")

        self.assertEqual(response.status_code, 204)
        delete_objects.assert_called_once_with(["user-image.png"])
        self.assertTrue(collection.reference.deleted)


if __name__ == "__main__":
    unittest.main()
