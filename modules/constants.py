"""
Constants and configurations for AutoAnnotate AI.
"""
from pathlib import Path

# Project Root and Directories
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
ASSETS_DIR = BASE_DIR / "assets"

# Ensure runtime directories exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# App Branding
APP_TITLE = "AutoAnnotate AI – Mathematics Edition"
APP_SUBTITLE = "An Audio-Synchronized Automatic Annotation System for Mathematics."
APP_DESCRIPTION = "Upload a mathematics question image and teacher explanation audio to automatically generate a synchronized teaching video with equations, mathematical steps, highlights, diagrams and annotations."
APP_BADGE = "ONLY FOR MATHEMATICS"
APP_ICON = "📐"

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

# Whisper Speech-to-Text Configuration (Phase 2)
WHISPER_DEFAULT_MODEL = "tiny"
WHISPER_DEFAULT_DEVICE = "cpu"
WHISPER_DEFAULT_COMPUTE_TYPE = "int8"
