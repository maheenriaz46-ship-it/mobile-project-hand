import os
import cloudinary

cloudinary.config(
    cloud_name=os.getenv("CLOUDINARY_CLOUD_NAME", "dgwvj6d9f"),
    api_key=os.getenv("CLOUDINARY_API_KEY", "319747968129495"),
    api_secret=os.getenv("CLOUDINARY_API_SECRET", "nEZmKxqHZtgl54nS16ElUUakUpQ"),
    secure=True,
)

import cloudinary.uploader

if __name__ == "__main__":
    result = cloudinary.uploader.upload("images/IMG-20250611-WA0018.jpg")
    print(result["secure_url"])