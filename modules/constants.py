"""
Constants and configurations for AutoAnnotate AI.
"""
from pathlib import Path

# Project Root and Directories
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
ASSETS_DIR = BASE_DIR / "assets"

# App Branding
APP_TITLE = "AutoAnnotate AI"
APP_SUBTITLE = "Smart Educational Video Generator — Syncing Spoken Explanations with Visual Annotations"
APP_ICON = "✏️"

# Supported File Formats
ALLOWED_IMAGE_EXTENSIONS = ["png", "jpg", "jpeg"]
ALLOWED_AUDIO_EXTENSIONS = ["mp3", "wav", "m4a"]

# File MIME types lookup for audio playback and metadata
AUDIO_MIME_TYPES = {
    "mp3": "audio/mp3",
    "wav": "audio/wav",
    "m4a": "audio/mp4",
}

# Max recommended upload sizes (in MB) for user guidance
MAX_IMAGE_SIZE_MB = 10
MAX_AUDIO_SIZE_MB = 50
