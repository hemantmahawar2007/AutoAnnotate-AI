"""
AutoAnnotate AI - Phase 1 Streamlit Application

A tool for transforming static educational content and spoken explanations
into synchronized, teacher-annotated video lessons.

Phase 1 focuses on:
- Clean and modern dashboard UI
- Upload handling for images (PNG, JPG, JPEG) and audio (MP3, WAV, M4A)
- Image preview and audio playback controls
- Audio filename and format display
- Multi-file validation with clear feedback
- Clear demarcation for upcoming Phase 2 generation pipeline
"""
import streamlit as st
from modules.constants import (
    APP_TITLE,
    APP_ICON,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_AUDIO_EXTENSIONS,
)
from modules.file_handler import (
    get_image_info,
    get_audio_info,
    validate_inputs,
)
from modules.ui_components import (
    load_css,
    render_header,
    render_sidebar,
    render_validation_status,
    render_image_preview_card,
    render_audio_player_card,
    render_upcoming_generation_card,
)


def main() -> None:
    """Main application routine."""
    # 1. Configure the Streamlit page layout and metadata
    st.set_page_config(
        page_title=f"{APP_TITLE} - Educational Video Generator",
        page_icon=APP_ICON,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # 2. Inject custom CSS for clean, professional appearance
    load_css()

    # 3. Render Top Banner Header
    render_header()

    # 4. Uploaders Section (Two-column layout for responsive workflow)
    col_img, col_audio = st.columns(2, gap="large")

    with col_img:
        st.subheader("1. Question or Content Image")
        st.caption(f"Supported formats: {', '.join([ext.upper() for ext in ALLOWED_IMAGE_EXTENSIONS])}")
        image_file = st.file_uploader(
            label="Upload question image",
            type=ALLOWED_IMAGE_EXTENSIONS,
            key="image_uploader",
            help="Upload the problem statement, textbook diagram, or slide.",
        )

    with col_audio:
        st.subheader("2. Teacher's Explanation Audio")
        st.caption(f"Supported formats: {', '.join([ext.upper() for ext in ALLOWED_AUDIO_EXTENSIONS])}")
        audio_file = st.file_uploader(
            label="Upload explanation audio",
            type=ALLOWED_AUDIO_EXTENSIONS,
            key="audio_uploader",
            help="Upload the audio recording of the teacher explaining the solution.",
        )

    # 5. Extract Metadata for Validated Files
    image_info = get_image_info(image_file) if image_file else None
    audio_info = get_audio_info(audio_file) if audio_file else None

    # 6. Validate Upload Status
    is_ready, validation_msg, status_flags = validate_inputs(image_file, audio_file)

    # 7. Render Validation Banner
    st.markdown("---")
    render_validation_status(is_ready, validation_msg, status_flags)

    # 8. Render Previews Section (Two-column layout)
    st.markdown("### Upload Previews & Specifications")
    preview_col1, preview_col2 = st.columns(2, gap="large")

    with preview_col1:
        render_image_preview_card(image_file, image_info)

    with preview_col2:
        render_audio_player_card(audio_file, audio_info)

    # 9. Next Phase: Generation Section (Disabled / clearly marked)
    render_upcoming_generation_card(is_ready)

    # 10. Sidebar updates with current input status
    render_sidebar(
        is_ready=is_ready,
        has_image=status_flags["has_image"],
        has_audio=status_flags["has_audio"],
    )


if __name__ == "__main__":
    main()
