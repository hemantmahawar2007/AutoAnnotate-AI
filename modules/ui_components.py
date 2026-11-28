"""
UI layout, styling, and reusable visual components for AutoAnnotate AI.
"""
import json
import streamlit as st
from pathlib import Path
from typing import Dict, Any, Optional
from modules.constants import (
    APP_TITLE,
    APP_SUBTITLE,
    APP_ICON,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_AUDIO_EXTENSIONS,
    ASSETS_DIR,
)


def load_css() -> None:
    """Load and inject custom CSS from the assets directory."""
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            css_content = f.read()
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


def render_header() -> None:
    """Render the dashboard top hero banner and project introduction."""
    st.markdown(
        f"""
        <div class="hero-container">
            <span class="hero-badge">Phase 2 &bull; Audio Processing &amp; Speech-to-Text</span>
            <h1 class="hero-title">{APP_ICON} {APP_TITLE}</h1>
            <p class="hero-subtitle">{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(
    is_ready: bool,
    has_image: bool,
    has_audio: bool,
    has_transcript: bool = False,
) -> None:
    """Render the sidebar with workflow context, status checklist, and specifications."""
    with st.sidebar:
        st.title("Project Overview")
        st.caption("Physics Wallah Internship Screening")
        st.markdown("---")

        st.subheader("Pipeline Status")

        # Step 1: Input & Validation (Phase 1)
        phase1_icon = "🟢" if (has_image and has_audio) else ("🟡" if (has_image or has_audio) else "⚪")
        st.markdown(f"**{phase1_icon} Phase 1: Inputs & Previews**")
        st.write(
            f"- Image: {'Uploaded' if has_image else 'Pending'}\n"
            f"- Audio: {'Uploaded' if has_audio else 'Pending'}"
        )

        # Step 2: Speech-to-Text (Phase 2)
        phase2_icon = "🟢" if has_transcript else ("🟡" if has_audio else "⚪")
        st.markdown(f"**{phase2_icon} Phase 2: Speech-to-Text (Whisper)**")
        st.write(
            f"- Model: Faster-Whisper (tiny, int8)\n"
            f"- Transcript: {'Generated' if has_transcript else 'Pending'}"
        )

        # Step 3: Upcoming Video Synthesis (Phase 3)
        st.markdown("**⚪ Phase 3: Video Synthesis**")
        st.caption("Whiteboard animations, equation sync & MP4 video export.")

        st.markdown("---")
        st.subheader("Technical Specs")
        st.markdown(
            """
            - **STT Engine:** Faster-Whisper
            - **Model Size:** `tiny` (~75MB)
            - **Compute:** CPU (`int8` quantization)
            - **Cost:** $0.00 (100% Free & Local)
            """
        )

        st.markdown("---")
        st.subheader("Accepted Formats")
        st.markdown(
            f"- **Images:** `.{', .'.join(ALLOWED_IMAGE_EXTENSIONS)}`\n"
            f"- **Audio:** `.{', .'.join(ALLOWED_AUDIO_EXTENSIONS)}`"
        )


def render_validation_status(is_ready: bool, message: str, status_flags: Dict[str, bool]) -> None:
    """
    Render validation notices based on input states.

    Args:
        is_ready: True if both image and audio are provided.
        message: Informational or validation prompt for the user.
        status_flags: Dictionary with has_image and has_audio booleans.
    """
    if is_ready:
        st.success(f"**Ready for Processing:** {message}", icon="✅")
    elif status_flags["has_image"] and not status_flags["has_audio"]:
        st.warning(f"**Action Required:** {message}", icon="⚠️")
    elif not status_flags["has_image"] and status_flags["has_audio"]:
        st.warning(f"**Action Required:** {message}", icon="⚠️")
    else:
        st.info(f"**Getting Started:** {message}", icon="ℹ️")


def render_image_preview_card(image_file, image_info: Optional[Dict[str, Any]]) -> None:
    """
    Render the image upload preview and metadata pills.

    Args:
        image_file: Streamlit file object.
        image_info: Image metadata dictionary from get_image_info.
    """
    if image_file and image_info:
        st.markdown("#### Image Preview")
        st.image(image_file, caption=image_info.get("name"), use_container_width=True)

        st.markdown(
            f"""
            <div class="meta-pills">
                <span class="meta-pill-accent">Format: {image_info.get('format')}</span>
                <span class="meta-pill">Dimensions: {image_info.get('resolution')}</span>
                <span class="meta-pill">Size: {image_info.get('size_str')}</span>
                <span class="meta-pill">Color Mode: {image_info.get('mode', 'RGB')}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div style="border: 2px dashed #cbd5e1; border-radius: 10px; padding: 2.5rem; text-align: center; color: #64748b;">
                <p style="font-size: 1.5rem; margin-bottom: 0.5rem;">🖼️</p>
                <p style="margin: 0; font-weight: 500;">No image uploaded yet</p>
                <p style="margin: 0; font-size: 0.85rem; color: #94a3b8;">Upload a question or whiteboard capture (PNG, JPG, JPEG)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_audio_player_card(audio_file, audio_info: Optional[Dict[str, Any]]) -> None:
    """
    Render the audio playback controls and format metadata.

    Args:
        audio_file: Streamlit file object or file path.
        audio_info: Audio metadata dictionary from get_audio_info.
    """
    if audio_file and audio_info:
        st.markdown("#### Audio Playback")
        # Native Streamlit audio playback component
        st.audio(audio_file, format=audio_info.get("mime_type", "audio/mp3"))

        st.markdown(
            f"""
            <div class="meta-pills">
                <span class="meta-pill-accent">Format: {audio_info.get('format')}</span>
                <span class="meta-pill">Filename: {audio_info.get('name')}</span>
                <span class="meta-pill">Size: {audio_info.get('size_str')}</span>
                <span class="meta-pill">MIME: {audio_info.get('mime_type')}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div style="border: 2px dashed #cbd5e1; border-radius: 10px; padding: 2.5rem; text-align: center; color: #64748b;">
                <p style="font-size: 1.5rem; margin-bottom: 0.5rem;">🎙️</p>
                <p style="margin: 0; font-weight: 500;">No audio uploaded yet</p>
                <p style="margin: 0; font-size: 0.85rem; color: #94a3b8;">Upload a teacher explanation recording (MP3, WAV, M4A)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_transcription_results(
    transcript_data: Dict[str, Any],
    json_path: Optional[Path] = None,
) -> None:
    """
    Render structured speech-to-text results, timestamps table, and download button.

    Args:
        transcript_data: Transcription dictionary returned by transcribe_audio.
        json_path: Optional path to the saved JSON file in outputs/.
    """
    st.markdown("---")
    st.markdown("### 📝 Speech-to-Text Transcription Results (Phase 2)")

    # 1. Metric summary row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        lang = transcript_data.get("language", "Unknown").upper()
        prob = transcript_data.get("language_probability", 0.0) * 100
        st.metric(label="Detected Language", value=f"{lang} ({prob:.1f}%)")

    with col2:
        duration = transcript_data.get("duration_seconds", 0.0)
        st.metric(label="Audio Duration", value=f"{duration:.2f} s")

    with col3:
        seg_count = transcript_data.get("segment_count", len(transcript_data.get("segments", [])))
        st.metric(label="Speech Segments", value=str(seg_count))

    with col4:
        proc_time = transcript_data.get("processing_time_seconds", 0.0)
        st.metric(label="Inference Time", value=f"{proc_time:.2f} s")

    # 2. Complete verbatim transcript
    st.markdown("#### Full Transcript")
    full_text = transcript_data.get("full_text", "")
    if full_text:
        st.markdown(
            f"""
            <div class="transcript-card">
                {full_text}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("No speech detected in this audio file.")

    # 3. Segments with timestamps breakdown
    segments = transcript_data.get("segments", [])
    if segments:
        with st.expander(f"⏱️ Detailed Timestamped Segments ({len(segments)} segments)", expanded=True):
            for seg in segments:
                start_fmt = f"{seg['start']:.2f}s"
                end_fmt = f"{seg['end']:.2f}s"
                text = seg.get("text", "")

                st.markdown(
                    f"""
                    <div class="segment-item">
                        <span class="timestamp-badge">⏱️ {start_fmt} &rarr; {end_fmt}</span>
                        <span>{text}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # 4. JSON Export & Download
    json_bytes = json.dumps(transcript_data, indent=2, ensure_ascii=False)
    file_name = json_path.name if json_path else f"{Path(transcript_data.get('audio_file', 'transcript')).stem}_transcript.json"

    st.markdown("#### Export Structured Transcript")
    col_dl, col_path = st.columns([1, 2])

    with col_dl:
        st.download_button(
            label="📥 Download Transcript JSON",
            data=json_bytes,
            file_name=file_name,
            mime="application/json",
            use_container_width=True,
        )

    with col_path:
        if json_path:
            st.caption(f"💾 Saved locally to: `{json_path.relative_to(json_path.parent.parent)}`")


def render_upcoming_generation_card(is_ready: bool, has_transcript: bool = False) -> None:
    """
    Render the action section with the upcoming Phase 3 video generation button.

    Args:
        is_ready: True if both inputs have been uploaded and validated.
        has_transcript: True if speech-to-text transcript has been generated.
    """
    st.markdown("---")
    st.markdown("### 🎬 Next Phase: Video Annotation Pipeline (Phase 3)")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown(
            """
            In **Phase 3**, the system will combine:
            1. The uploaded question image.
            2. The timestamped speech segments extracted by Faster-Whisper.
            3. Whiteboard stroke animation engine and synchronized audio to render a complete **MP4 video**.
            """
        )

    with col2:
        st.write("")
        st.write("")
        button_label = "🎬 Generate Annotated Video (Phase 3)"
        help_text = (
            "Phase 2 complete! Video synthesis will be implemented in Phase 3."
            if has_transcript
            else "Complete transcription first before generating the video."
        )

        st.button(
            label=button_label,
            disabled=True,
            help=help_text,
            use_container_width=True,
        )
        st.caption("🔒 *Feature reserved for Phase 3 implementation.*")
