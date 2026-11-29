"""
Speech-to-Text transcription engine using Faster-Whisper.
Extracts verbatim speech, timestamps for every segment, and serializes structured JSON.
"""
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

# Robust PyAV compatibility patch:
# Newer PyAV versions removed 'metadata_errors' from av.open, which faster-whisper calls internally.
# Monkey-patching av.open ensures seamless compatibility across all versions of PyAV.
try:
    import av
    _orig_av_open = av.open

    def _safe_av_open(*args, **kwargs):
        kwargs.pop("metadata_errors", None)
        return _orig_av_open(*args, **kwargs)

    av.open = _safe_av_open
except Exception:
    pass

from faster_whisper import WhisperModel
from modules.constants import (
    OUTPUTS_DIR,
    WHISPER_DEFAULT_MODEL,
    WHISPER_DEFAULT_DEVICE,
    WHISPER_DEFAULT_COMPUTE_TYPE,
)

# In-memory model cache for CLI/module execution outside Streamlit
_GLOBAL_MODEL_CACHE: Dict[str, WhisperModel] = {}


def load_whisper_model(
    model_size: str = WHISPER_DEFAULT_MODEL,
    device: str = WHISPER_DEFAULT_DEVICE,
    compute_type: str = WHISPER_DEFAULT_COMPUTE_TYPE,
) -> WhisperModel:
    """
    Load and cache the Faster-Whisper model.
    Falls back gracefully to 'float32' or default if 'int8' is not supported by the system.

    Args:
        model_size: Model identifier ('tiny', 'base', etc.).
        device: 'cpu' or 'mps' / 'cuda'.
        compute_type: 'int8', 'float32', or 'default'.

    Returns:
        Instantiated WhisperModel object.
    """
    cache_key = f"{model_size}_{device}_{compute_type}"
    if cache_key in _GLOBAL_MODEL_CACHE:
        return _GLOBAL_MODEL_CACHE[cache_key]

    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as e:
        # Fallback to float32 or default if int8 computation is not supported by backend
        print(f"[Whisper] compute_type='{compute_type}' fallback due to: {e}")
        model = WhisperModel(model_size, device=device, compute_type="default")

    _GLOBAL_MODEL_CACHE[cache_key] = model
    return model


def transcribe_audio(
    audio_path: Path | str,
    model_size: str = WHISPER_DEFAULT_MODEL,
    device: str = WHISPER_DEFAULT_DEVICE,
    compute_type: str = WHISPER_DEFAULT_COMPUTE_TYPE,
    beam_size: int = 5,
) -> Dict[str, Any]:
    """
    Transcribe an audio file into text and structured timestamped segments.

    Args:
        audio_path: Path to the target audio file.
        model_size: Whisper model size (default: 'tiny').
        device: Device to run on (default: 'cpu').
        compute_type: Precision type (default: 'int8').
        beam_size: Beam search width.

    Returns:
        Structured dictionary containing transcript metadata and segment timestamps.
    """
    audio_path_obj = Path(audio_path)
    if not audio_path_obj.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    start_time = time.time()
    model = load_whisper_model(model_size=model_size, device=device, compute_type=compute_type)

    # Execute speech-to-text
    segments_generator, info = model.transcribe(
        str(audio_path_obj),
        beam_size=beam_size,
        word_timestamps=False,  # Segment-level timestamps for Phase 2
    )

    segments_list: List[Dict[str, Any]] = []
    full_transcript_parts: List[str] = []

    for idx, seg in enumerate(segments_generator):
        text_clean = seg.text.strip()
        if text_clean:
            full_transcript_parts.append(text_clean)
        segments_list.append(
            {
                "id": idx,
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "text": text_clean,
            }
        )

    processing_time = round(time.time() - start_time, 2)
    full_transcript = " ".join(full_transcript_parts)

    result_data = {
        "audio_file": audio_path_obj.name,
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "duration_seconds": round(info.duration, 2),
        "processing_time_seconds": processing_time,
        "model": model_size,
        "compute_type": compute_type,
        "full_text": full_transcript,
        "segment_count": len(segments_list),
        "segments": segments_list,
    }

    return result_data


def save_transcript_json(
    transcript_data: Dict[str, Any],
    output_dir: Path = OUTPUTS_DIR,
    base_name: Optional[str] = None,
) -> Path:
    """
    Save the transcript and timestamps into structured JSON inside the outputs directory.

    Args:
        transcript_data: Transcription dictionary returned by transcribe_audio.
        output_dir: Target directory (default: outputs/).
        base_name: Optional base filename. Defaults to audio_file stem.

    Returns:
        Path to the saved JSON file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if base_name:
        clean_stem = Path(base_name).stem
    else:
        clean_stem = Path(transcript_data.get("audio_file", "transcript")).stem

    json_filename = f"{clean_stem}_transcript.json"
    target_path = output_dir / json_filename

    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(transcript_data, f, indent=2, ensure_ascii=False)

    return target_path
