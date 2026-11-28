"""
File handling, validation, and metadata extraction for AutoAnnotate AI.
"""
import os
from typing import Dict, Any, Optional, Tuple
from PIL import Image
from modules.constants import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_AUDIO_EXTENSIONS,
    AUDIO_MIME_TYPES,
)


def format_file_size(size_bytes: int) -> str:
    """Format file size in bytes to human-readable string (KB or MB)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.2f} MB"


def get_image_info(uploaded_file) -> Optional[Dict[str, Any]]:
    """
    Extract metadata from an uploaded image file using Pillow.

    Args:
        uploaded_file: Streamlit UploadedFile object.

    Returns:
        Dictionary with image filename, format, dimensions, size, and mode.
    """
    if uploaded_file is None:
        return None

    try:
        # Read image with PIL to inspect dimensions without loading the entire stream in memory repeatedly
        image = Image.open(uploaded_file)
        width, height = image.size
        ext = uploaded_file.name.split(".")[-1].upper() if "." in uploaded_file.name else "UNKNOWN"
        size_bytes = uploaded_file.size

        # Reset pointer for subsequent reads in Streamlit
        uploaded_file.seek(0)

        return {
            "name": uploaded_file.name,
            "format": image.format or ext,
            "extension": ext,
            "width": width,
            "height": height,
            "resolution": f"{width} × {height} px",
            "size_bytes": size_bytes,
            "size_str": format_file_size(size_bytes),
            "mode": image.mode,
        }
    except Exception as e:
        return {
            "name": uploaded_file.name,
            "format": "Unknown",
            "extension": uploaded_file.name.split(".")[-1].upper(),
            "resolution": "Unknown",
            "size_bytes": uploaded_file.size,
            "size_str": format_file_size(uploaded_file.size),
            "error": str(e),
        }


def get_audio_info(uploaded_file) -> Optional[Dict[str, Any]]:
    """
    Extract metadata from an uploaded audio file.

    Args:
        uploaded_file: Streamlit UploadedFile object.

    Returns:
        Dictionary with audio filename, format/extension, MIME type, and file size.
    """
    if uploaded_file is None:
        return None

    file_ext = uploaded_file.name.split(".")[-1].lower() if "." in uploaded_file.name else ""
    raw_type = getattr(uploaded_file, "type", None)
    mime_type = AUDIO_MIME_TYPES.get(file_ext, raw_type or "audio/unknown")
    size_bytes = uploaded_file.size

    return {
        "name": uploaded_file.name,
        "format": file_ext.upper(),
        "extension": file_ext,
        "mime_type": mime_type,
        "size_bytes": size_bytes,
        "size_str": format_file_size(size_bytes),
    }


def validate_inputs(
    image_file, audio_file
) -> Tuple[bool, str, Dict[str, bool]]:
    """
    Validate the status of uploaded input files.

    Args:
        image_file: Streamlit UploadedFile object or None.
        audio_file: Streamlit UploadedFile object or None.

    Returns:
        Tuple of (is_complete, status_message, status_flags_dict).
    """
    has_image = image_file is not None
    has_audio = audio_file is not None

    status_flags = {
        "has_image": has_image,
        "has_audio": has_audio,
        "is_ready": has_image and has_audio,
    }

    if not has_image and not has_audio:
        message = "Please upload both a question image and an explanation audio to begin."
        return False, message, status_flags

    if has_image and not has_audio:
        message = "Image uploaded successfully! Please upload the corresponding audio explanation."
        return False, message, status_flags

    if not has_image and has_audio:
        message = "Audio uploaded successfully! Please upload the question image to annotate."
        return False, message, status_flags

    message = "All inputs uploaded successfully! Ready for annotation processing."
    return True, message, status_flags
