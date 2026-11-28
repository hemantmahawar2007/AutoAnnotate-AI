"""
AutoAnnotate AI - Streamlit Application

Phase 1: Input Interface & Validation Dashboard
Phase 2: Local Audio Processing & Speech-to-Text with Faster-Whisper

A tool for transforming static educational content and spoken explanations
into synchronized, teacher-annotated video lessons.
"""
from pathlib import Path
import streamlit as st

from modules.constants import (
    APP_TITLE,
    APP_ICON,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_AUDIO_EXTENSIONS,
    UPLOADS_DIR,
    OUTPUTS_DIR,
)
from modules.file_handler import (
    get_image_info,
    get_audio_info,
    validate_inputs,
)
from modules.audio_processor import save_audio_safely
from modules.transcription import (
    transcribe_audio,
    save_transcript_json,
)
from modules.ui_components import (
    load_css,
    render_header,
    render_sidebar,
    render_validation_status,
    render_image_preview_card,
    render_audio_player_card,
    render_transcription_results,
    render_upcoming_generation_card,
)


def init_session_state() -> None:
    """Initialize persistent session state keys."""
    if "transcript_data" not in st.session_state:
        st.session_state["transcript_data"] = None
    if "transcript_json_path" not in st.session_state:
        st.session_state["transcript_json_path"] = None
    if "saved_audio_path" not in st.session_state:
        st.session_state["saved_audio_path"] = None
    if "last_processed_audio" not in st.session_state:
        st.session_state["last_processed_audio"] = None


def main() -> None:
    """Main application routine."""
    # 1. Page Configuration
    st.set_page_config(
        page_title=f"{APP_TITLE} - Phase 2 Audio STT",
        page_icon=APP_ICON,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()

    # 2. Inject custom CSS
    load_css()

    # 3. Top Banner Header
    render_header()

    # 4. Uploaders Section (Two-column responsive layout)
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

        # Quick test helper if test_audio.wav exists locally
        sample_audio_path = Path("test_audio.wav")
        use_sample = False
        if sample_audio_path.exists() and audio_file is None:
            if st.checkbox("💡 Use bundled sample recording (`test_audio.wav`) for quick testing"):
                use_sample = True
                audio_file = open(sample_audio_path, "rb")

    # 5. Extract Metadata for Validated Files
    image_info = get_image_info(image_file) if image_file else None
    audio_info = get_audio_info(audio_file) if audio_file else None

    # Reset transcript cache if the audio file changed
    current_audio_name = getattr(audio_file, "name", None)
    if current_audio_name != st.session_state.get("last_processed_audio"):
        st.session_state["transcript_data"] = None
        st.session_state["transcript_json_path"] = None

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

    # 9. Phase 2: Speech-to-Text Transcription Action Trigger
    if audio_file is not None:
        st.markdown("---")
        st.markdown("### 🎙️ Speech-to-Text Processing (Phase 2)")
        col_btn, col_info = st.columns([1, 2])

        with col_btn:
            transcribe_btn = st.button(
                "🚀 Transcribe Speech with Faster-Whisper",
                type="primary",
                use_container_width=True,
                help="Run local Faster-Whisper STT (tiny model, int8 CPU).",
            )

        with col_info:
            st.caption(
                "⚡ Runs 100% locally on CPU (`int8` quantization). Zero cloud API costs or external network requests."
            )

        if transcribe_btn:
            # 1. Progress indicator
            with st.spinner("⏳ Saving audio and transcribing with Faster-Whisper (tiny model, int8 CPU)..."):
                try:
                    # Save safely in uploads/
                    saved_path, err = save_audio_safely(audio_file, destination_dir=UPLOADS_DIR)
                    if err or not saved_path:
                        st.error(f"Error saving audio: {err}")
                    else:
                        st.session_state["saved_audio_path"] = saved_path

                        # Run transcription
                        transcript_result = transcribe_audio(
                            audio_path=saved_path,
                            model_size="tiny",
                            device="cpu",
                            compute_type="int8",
                        )

                        # Save structured JSON in outputs/
                        json_file = save_transcript_json(
                            transcript_data=transcript_result,
                            output_dir=OUTPUTS_DIR,
                            base_name=getattr(audio_file, "name", "recording"),
                        )

                        # Store in session state
                        st.session_state["transcript_data"] = transcript_result
                        st.session_state["transcript_json_path"] = json_file
                        st.session_state["last_processed_audio"] = current_audio_name

                        st.toast("✅ Transcription and timestamps generated successfully!", icon="🎉")

                except Exception as e:
                    st.error(f"❌ An error occurred during transcription: {str(e)}")

    # 10. Render Transcription Results if Available
    if st.session_state.get("transcript_data") is not None:
        render_transcription_results(
            transcript_data=st.session_state["transcript_data"],
            json_path=st.session_state.get("transcript_json_path"),
        )

    # 11. Upcoming Phase 3 Video Generation Placeholder
    render_upcoming_generation_card(
        is_ready=is_ready,
        has_transcript=st.session_state.get("transcript_data") is not None,
    )

    # 12. Sidebar updates with current input and transcript status
    render_sidebar(
        is_ready=is_ready,
        has_image=status_flags["has_image"],
        has_audio=status_flags["has_audio"],
        has_transcript=st.session_state.get("transcript_data") is not None,
    )

    # Close file if opened locally
    if use_sample and hasattr(audio_file, "close"):
        audio_file.close()


if __name__ == "__main__":
    main()
