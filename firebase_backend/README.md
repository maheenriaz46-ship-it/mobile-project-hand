# Firebase backend

This is a separate backend. The existing `BE_hand_written_digitizer` backend
is left unchanged. This API keeps its HTTP routes and OCR/export behavior while
using Firebase Authentication, Cloud Firestore, and Firebase Storage.

The OCR dependencies include PyTorch and Transformers, so the Python API is
packaged for Cloud Run rather than a small Firebase Function. Cloud Run uses
the Firebase project's service account to access Firebase services.

## Run locally with Firebase emulators

1. Install Node.js and the Firebase CLI if they are not already installed:

   ```powershell
   npm install -g firebase-tools
   ```

   The Firebase Emulator Suite on the current CLI also requires JDK 21 or newer.

2. From the repository root, start the emulators in one terminal:

   ```powershell
   firebase emulators:start --project demo-handwritten-digitizer --config firebase_backend/firebase.json --only auth,firestore,storage
   ```

3. In a second terminal, set up the Python environment and start the API:

   ```powershell
   cd firebase_backend
   Copy-Item .env.example .env
   python -m pip install -r requirements.txt
   python -m uvicorn main:app --host 0.0.0.0 --port 8081
   ```

4. Point Flutter at the new API while keeping the old API as the default:

   ```powershell
   cd hand_written_digitizer
   flutter run -d chrome --dart-define=DIGITIZER_API_BASE_URL=http://127.0.0.1:8081
   ```

The emulator configuration denies direct client reads and writes. The API
authenticates Firebase ID tokens and scopes each Firestore/Storage operation
to that user's UID.

## Configure a real Firebase project

Enable **Email/Password Authentication**, create **Cloud Firestore** and
**Cloud Storage**, and set these environment variables for the API:

- `FIREBASE_PROJECT_ID`
- `FIREBASE_STORAGE_BUCKET`
- `FIREBASE_WEB_API_KEY`

Do not commit `.env`, service-account keys, or other credentials. For Cloud Run, use its attached service account and grant it **Cloud Datastore
User** and **Storage Object Admin** permissions. Then build from the repository
root:

```powershell
docker build -f firebase_backend/Dockerfile -t handwritten-digitizer-firebase .
```

Deploy that image to Cloud Run in the same Google Cloud project, configure the
three variables above, and pass the Cloud Run URL to Flutter using
`DIGITIZER_API_BASE_URL`. Cloud Run deployment requires a Firebase project on
the Blaze plan. The project ID and Firebase web API key are not included here;
the emulator setup works without either.

## API features

- Email/password sign-up, sign-in, and session refresh through Firebase Auth
- Image upload, OCR, document summary, and segmentation
- Per-user history, deletion of a document and its Storage objects
- PDF and DOCX exports that retain the original page
- Both multipart and browser-friendly Base64 image uploads
