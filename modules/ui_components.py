"""
UI layout, styling, and reusable visual components for AutoAnnotate AI.
"""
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
            <span class="hero-badge">Phase 1 &bull; Interface &amp; Validation</span>
            <h1 class="hero-title">{APP_ICON} {APP_TITLE}</h1>
            <p class="hero-subtitle">{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(is_ready: bool, has_image: bool, has_audio: bool) -> None:
    """Render the sidebar with workflow context, status checklist, and specifications."""
    with st.sidebar:
        st.title("Project Overview")
        st.caption("Physics Wallah Internship Screening")
        st.markdown("---")

        st.subheader("Pipeline Status")

        # Step 1: Input & Validation (Phase 1)
        phase1_icon = "🟢" if is_ready else ("🟡" if (has_image or has_audio) else "⚪")
        st.markdown(f"**{phase1_icon} Phase 1: Inputs & Previews**")
        st.write(
            f"- Image: {'Uploaded' if has_image else 'Pending'}\n"
            f"- Audio: {'Uploaded' if has_audio else 'Pending'}"
        )

        # Step 2 & 3: Upcoming Phases
        st.markdown("**⚪ Phase 2: Speech & AI Sync**")
        st.caption("Whisper transcription, formula recognition, key-moment timestamping.")

        st.markdown("**⚪ Phase 3: Video Synthesis**")
        st.caption("Dynamic teacher hand annotations, equation rendering & video export.")

        st.markdown("---")
        st.subheader("Accepted Formats")
        st.markdown(
            f"- **Images:** `.{', .'.join(ALLOWED_IMAGE_EXTENSIONS)}`\n"
            f"- **Audio:** `.{', .'.join(ALLOWED_AUDIO_EXTENSIONS)}`"
        )

        st.markdown("---")
        st.subheader("Phase 1 Deliverables")
        st.markdown(
            """
            - [x] Streamlit dashboard
            - [x] Image uploader & preview
            - [x] Audio uploader & playback
            - [x] Audio format/metadata display
            - [x] Missing file validation
            - [x] Planned generation trigger
            """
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
        st.success(f"**Ready for Phase 2:** {message}", icon="✅")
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
        audio_file: Streamlit file object.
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


def render_upcoming_generation_card(is_ready: bool) -> None:
    """
    Render the action section with the upcoming Phase 2/3 video generation button.

    Args:
        is_ready: True if both inputs have been uploaded and validated.
    """
    st.markdown("---")
    st.markdown("### Next Phase: Video Annotation Pipeline")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown(
            """
            When Phase 2 & 3 are unlocked, clicking the button will:
            1. Transcribe the audio recording using speech-to-text.
            2. Match spoken teacher keywords with visual elements on the image.
            3. Synthesize sequential handwriting strokes, formulas, and arrows.
            4. Export a synchronized high-definition MP4 educational video.
            """
        )

    with col2:
        st.write("")
        st.write("")
        # The button is clearly marked as disabled for Phase 1 as required
        button_label = "🎬 Generate Annotated Video (Phase 2 & 3)"
        help_text = (
            "Phase 1 is complete! Video generation will be connected in Phase 2 & 3 after review."
            if is_ready
            else "Upload both an image and an audio recording to enable video generation in upcoming phases."
        )

        st.button(
            label=button_label,
            disabled=True,
            help=help_text,
            use_container_width=True,
        )
        st.caption("🔒 *Feature locked until Phase 2 implementation.*")
