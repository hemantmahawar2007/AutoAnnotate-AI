"""
Audio processing, validation, and safe file persistence for AutoAnnotate AI.
"""
import os
import re
import time
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from modules.constants import (
    UPLOADS_DIR,
    ALLOWED_AUDIO_EXTENSIONS,
    MAX_AUDIO_SIZE_MB,
)


def sanitize_filename(filename: str) -> str:
    """
    Sanitize an uploaded filename to prevent directory traversal and special character issues.

    Args:
        filename: Original filename from the user.

    Returns:
        Cleaned, safe filename string.
    """
    # Remove path elements
    clean_name = os.path.basename(filename)
    # Strip any characters outside alphanumerics, underscores, dashes, and periods
    clean_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", clean_name)
    # Prevent leading dots or empty names
    clean_name = clean_name.lstrip(".")
    if not clean_name:
        clean_name = f"audio_{int(time.time())}.wav"
    return clean_name


def validate_audio_file(uploaded_file) -> Tuple[bool, str]:
    """
    Validate that an audio file is non-empty, of an accepted format, and within size limits.

    Args:
        uploaded_file: Streamlit UploadedFile, file-like object, Path, or file path str.

    Returns:
        Tuple of (is_valid, error_message).
    """
    if uploaded_file is None:
        return False, "No audio file provided."

    name = getattr(uploaded_file, "name", "unknown")
    if isinstance(name, (os.PathLike, Path)):
        name = Path(name).name
    elif isinstance(name, str) and ("/" in name or "\\" in name):
        name = os.path.basename(name)
    elif isinstance(uploaded_file, (str, Path, os.PathLike)):
        name = os.path.basename(str(uploaded_file))

    size = getattr(uploaded_file, "size", None)
    if size is None or size == 0:
        if isinstance(uploaded_file, (str, Path, os.PathLike)):
            p = Path(uploaded_file)
            size = p.stat().st_size if p.exists() else 0
        elif hasattr(uploaded_file, "seek") and hasattr(uploaded_file, "tell"):
            try:
                pos = uploaded_file.tell()
                uploaded_file.seek(0, os.SEEK_END)
                size = uploaded_file.tell()
                uploaded_file.seek(pos)
            except Exception:
                size = 0
        elif hasattr(uploaded_file, "fileno"):
            try:
                size = os.fstat(uploaded_file.fileno()).st_size
            except Exception:
                size = 0
        else:
            size = 0

    # 1. Check for empty file
    if size <= 0:
        return False, f"The audio file '{name}' is empty (0 bytes). Please upload a valid recording."

    # 2. Check file size limits
    max_bytes = MAX_AUDIO_SIZE_MB * 1024 * 1024
    if size > max_bytes:
        return (
            False,
            f"The audio file exceeds the maximum allowed size of {MAX_AUDIO_SIZE_MB} MB.",
        )

    # 3. Check file extension
    ext = name.split(".")[-1].lower() if "." in name else ""
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        return (
            False,
            f"Unsupported format '.{ext}'. Supported audio formats: {', '.join(ALLOWED_AUDIO_EXTENSIONS).upper()}.",
        )

    return True, "Audio file is valid."


def save_audio_safely(
    uploaded_file, destination_dir: Path = UPLOADS_DIR
) -> Tuple[Optional[Path], Optional[str]]:
    """
    Safely persist an uploaded audio file into the uploads directory.

    Args:
        uploaded_file: Streamlit UploadedFile object, file-like object, Path, or file path str.
        destination_dir: Directory where the file should be saved.

    Returns:
        Tuple of (saved_file_path, error_message).
    """
    # Validate before saving
    is_valid, validation_msg = validate_audio_file(uploaded_file)
    if not is_valid:
        return None, validation_msg

    try:
        destination_dir.mkdir(parents=True, exist_ok=True)

        original_name = getattr(uploaded_file, "name", None)
        if original_name is None:
            if isinstance(uploaded_file, (str, Path, os.PathLike)):
                original_name = os.path.basename(str(uploaded_file))
            else:
                original_name = "audio_recording.wav"
        safe_base_name = sanitize_filename(str(original_name))

        # Prefix with timestamp to prevent collisions while preserving original filename
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        target_path = destination_dir / f"{timestamp}_{safe_base_name}"

        # Write file in chunks
        if isinstance(uploaded_file, (str, Path, os.PathLike)):
            with open(uploaded_file, "rb") as src, open(target_path, "wb") as dst:
                while True:
                    chunk = src.read(64 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
        else:
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
            with open(target_path, "wb") as f:
                while True:
                    chunk = uploaded_file.read(64 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)

        return target_path, None
    except Exception as e:
        return None, f"Failed to save audio file safely: {str(e)}"
