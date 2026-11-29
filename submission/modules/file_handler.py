"""
File handling, validation, and metadata extraction for AutoAnnotate AI.
"""
import os
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union
from PIL import Image
from modules.constants import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_AUDIO_EXTENSIONS,
    AUDIO_MIME_TYPES,
)


class VirtualUploadedFile:
    """
    Duck-typed wrapper adapting a local file Path into a Streamlit UploadedFile interface.
    Implements .name, .size, .type, .read, .seek, .tell, .getvalue, and __fspath__.
    """
    def __init__(self, file_path: Union[str, Path], mime_type: str = ""):
        self.path = Path(file_path).resolve()
        self.name = self.path.name
        self.size = self.path.stat().st_size if self.path.exists() else 0
        if not mime_type:
            ext = self.path.suffix.lstrip(".").lower()
            if ext in ("png", "jpg", "jpeg", "webp"):
                mime_type = f"image/{'jpeg' if ext in ('jpg', 'jpeg') else ext}"
            elif ext in ("wav", "mp3", "m4a", "ogg"):
                mime_type = f"audio/{'wav' if ext == 'wav' else ext}"
            else:
                mime_type = "application/octet-stream"
        self.type = mime_type
        self._f = None

    def read(self, *args):
        if self._f is None or self._f.closed:
            self._f = open(self.path, "rb")
        return self._f.read(*args)

    def seek(self, pos=0, whence=0):
        if self._f is None or self._f.closed:
            self._f = open(self.path, "rb")
        return self._f.seek(pos, whence)

    def tell(self):
        if self._f is None or self._f.closed:
            return 0
        return self._f.tell()

    def getvalue(self) -> bytes:
        with open(self.path, "rb") as f:
            return f.read()

    def __fspath__(self) -> str:
        return str(self.path)

    def __str__(self) -> str:
        return str(self.path)

    def __repr__(self) -> str:
        return f"VirtualUploadedFile({self.path.name}, size={self.size}, type={self.type})"

    def close(self):
        if self._f and not self._f.closed:
            self._f.close()
            self._f = None


def format_file_size(size_bytes: int) -> str:
    """Format file size in bytes to human-readable string (KB or MB)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.2f} MB"


def _safe_file_size(uploaded_file) -> int:
    """Safely determine file size in bytes across Streamlit UploadedFile, file objects, and Path/str."""
    if hasattr(uploaded_file, "size") and isinstance(uploaded_file.size, int):
        return uploaded_file.size
    if isinstance(uploaded_file, (str, Path, os.PathLike)):
        p = Path(uploaded_file)
        return p.stat().st_size if p.exists() else 0
    if hasattr(uploaded_file, "seek") and hasattr(uploaded_file, "tell"):
        try:
            pos = uploaded_file.tell()
            uploaded_file.seek(0, os.SEEK_END)
            sz = uploaded_file.tell()
            uploaded_file.seek(pos)
            return sz
        except Exception:
            pass
    if hasattr(uploaded_file, "fileno"):
        try:
            return os.fstat(uploaded_file.fileno()).st_size
        except Exception:
            pass
    return 0


def _safe_file_name(uploaded_file, default: str = "file") -> str:
    """Safely extract filename across Streamlit UploadedFile, file objects, and Path/str."""
    raw_name = getattr(uploaded_file, "name", None)
    if raw_name:
        if isinstance(raw_name, (str, Path, os.PathLike)):
            return os.path.basename(str(raw_name))
        return os.path.basename(str(raw_name))
    if isinstance(uploaded_file, (str, Path, os.PathLike)):
        return os.path.basename(str(uploaded_file))
    return default


def get_image_info(uploaded_file) -> Optional[Dict[str, Any]]:
    """
    Extract metadata from an uploaded image file or file path.

    Args:
        uploaded_file: Streamlit UploadedFile object, file path string, Path object, or file-like object.

    Returns:
        Dictionary with image filename, format, dimensions, size, and mode.
    """
    if uploaded_file is None:
        return None

    try:
        name = _safe_file_name(uploaded_file, "uploaded_image.png")
        size_bytes = _safe_file_size(uploaded_file)

        if isinstance(uploaded_file, (str, Path, os.PathLike)):
            with Image.open(uploaded_file) as image:
                width, height = image.size
                img_format = image.format
                img_mode = image.mode
        else:
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
            with Image.open(uploaded_file) as image:
                width, height = image.size
                img_format = image.format
                img_mode = image.mode
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)

        ext = name.split(".")[-1].upper() if "." in name else "UNKNOWN"

        return {
            "name": name,
            "format": img_format or ext,
            "extension": ext,
            "width": width,
            "height": height,
            "resolution": f"{width} × {height} px",
            "size_bytes": size_bytes,
            "size_str": format_file_size(size_bytes),
            "mode": img_mode,
        }
    except Exception as e:
        name = _safe_file_name(uploaded_file, "uploaded_image.png")
        size_bytes = _safe_file_size(uploaded_file)
        return {
            "name": name,
            "format": "Unknown",
            "extension": name.split(".")[-1].upper() if "." in name else "UNKNOWN",
            "resolution": "Unknown",
            "size_bytes": size_bytes,
            "size_str": format_file_size(size_bytes),
            "error": str(e),
        }


def get_audio_info(uploaded_file) -> Optional[Dict[str, Any]]:
    """
    Extract metadata from an uploaded audio file or file path.

    Args:
        uploaded_file: Streamlit UploadedFile object, file path string, Path object, or file-like object.

    Returns:
        Dictionary with audio filename, format/extension, MIME type, and file size.
    """
    if uploaded_file is None:
        return None

    try:
        name = _safe_file_name(uploaded_file, "audio_recording.wav")
        file_ext = name.split(".")[-1].lower() if "." in name else ""
        raw_type = getattr(uploaded_file, "type", None)
        mime_type = AUDIO_MIME_TYPES.get(file_ext, raw_type or "audio/unknown")
        size_bytes = _safe_file_size(uploaded_file)

        return {
            "name": name,
            "format": file_ext.upper(),
            "extension": file_ext,
            "mime_type": mime_type,
            "size_bytes": size_bytes,
            "size_str": format_file_size(size_bytes),
        }
    except Exception as e:
        name = _safe_file_name(uploaded_file, "audio_recording.wav")
        return {
            "name": name,
            "format": "UNKNOWN",
            "extension": "",
            "mime_type": "audio/unknown",
            "size_bytes": 0,
            "size_str": "0 B",
            "error": str(e),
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


def save_image_safely(
    uploaded_file, destination_dir: Optional[str] = None
) -> Tuple[Optional[str], Optional[str]]:
    """
    Safely persist an uploaded image file into the destination directory.

    Args:
        uploaded_file: Streamlit UploadedFile object or file-like object.
        destination_dir: Directory where the image should be saved.

    Returns:
        Tuple of (saved_file_path, error_message).
    """
    if uploaded_file is None:
        return None, "No image file provided."

    try:
        from pathlib import Path
        from modules.constants import UPLOADS_DIR
        dest_dir = Path(destination_dir) if destination_dir else UPLOADS_DIR
        dest_dir.mkdir(parents=True, exist_ok=True)

        original_name = _safe_file_name(uploaded_file, "uploaded_image.png")
        clean_name = os.path.basename(original_name).replace(" ", "_")
        dest_path = dest_dir / clean_name

        if isinstance(uploaded_file, (str, Path, os.PathLike)):
            with open(uploaded_file, "rb") as src, open(dest_path, "wb") as dst:
                dst.write(src.read())
        else:
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
            with open(dest_path, "wb") as f:
                f.write(uploaded_file.read())
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)

        return str(dest_path), None
    except Exception as e:
        return None, f"Failed to save image: {str(e)}"
