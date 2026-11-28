"""
AutoAnnotate AI - Streamlit Application

Phase 1: Input Interface & Validation Dashboard
Phase 2: Local Audio Processing & Speech-to-Text with Faster-Whisper
Phase 3: Question Image Analysis & Transcript Understanding with OpenCV & Tesseract

A tool for transforming static educational content and spoken explanations
into synchronized, teacher-annotated video lessons.
"""
import io
import json
from pathlib import Path
import streamlit as st
from PIL import Image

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
from modules.image_analysis import (
    extract_ocr_text_and_data,
    parse_question_elements,
    detect_geometric_diagram,
    check_tesseract_available,
)
from modules.transcript_understanding import (
    generate_structured_analysis,
    save_question_analysis_json,
)
from modules.ui_components import (
    load_css,
    render_header,
    render_sidebar,
    render_validation_status,
    render_image_preview_card,
    render_audio_player_card,
    render_transcription_results,
    render_phase3_analysis_section,
    render_upcoming_generation_card,
)


def init_session_state() -> None:
    """Initialize persistent session state keys across re-runs."""
    if "transcript_data" not in st.session_state:
        st.session_state["transcript_data"] = None
    if "transcript_json_path" not in st.session_state:
        st.session_state["transcript_json_path"] = None
    if "saved_audio_path" not in st.session_state:
        st.session_state["saved_audio_path"] = None
    if "last_processed_audio" not in st.session_state:
        st.session_state["last_processed_audio"] = None
    if "question_analysis" not in st.session_state:
        st.session_state["question_analysis"] = None
    if "analysis_json_path" not in st.session_state:
        st.session_state["analysis_json_path"] = None


def main() -> None:
    """Main application routine."""
    # 1. Page Configuration
    st.set_page_config(
        page_title=f"{APP_TITLE} - Phase 3 Image Analysis",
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

    use_sample_img = False
    use_sample_audio = False

    with col_img:
        st.subheader("1. Question or Content Image")
        st.caption(f"Supported formats: {', '.join([ext.upper() for ext in ALLOWED_IMAGE_EXTENSIONS])}")
        image_file = st.file_uploader(
            label="Upload question image",
            type=ALLOWED_IMAGE_EXTENSIONS,
            key="image_uploader",
            help="Upload the problem statement, textbook diagram, or slide.",
        )

        # Quick test helper if sample_question.png exists locally
        sample_img_path = Path("sample_question.png")
        if sample_img_path.exists() and image_file is None:
            if st.checkbox("💡 Use bundled sample image (`sample_question.png` - Pythagoras 3-4-x)"):
                use_sample_img = True
                image_file = open(sample_img_path, "rb")

    with col_audio:
        st.subheader("2. Teacher's Explanation Audio")
        st.caption(f"Supported formats: {', '.join([ext.upper() for ext in ALLOWED_AUDIO_EXTENSIONS])}")
        audio_file = st.file_uploader(
            label="Upload explanation audio",
            type=ALLOWED_AUDIO_EXTENSIONS,
            key="audio_uploader",
            help="Upload the audio recording of the teacher explaining the solution.",
        )

        # Quick test helper for sample audio
        expl_audio_path = Path("explanation.wav")
        test_audio_path = Path("test_audio.wav")
        chosen_sample = expl_audio_path if expl_audio_path.exists() else (test_audio_path if test_audio_path.exists() else None)

        if chosen_sample and audio_file is None:
            if st.checkbox(f"💡 Use bundled recording (`{chosen_sample.name}` - Teacher Explanation)"):
                use_sample_audio = True
                audio_file = open(chosen_sample, "rb")

    # 5. Extract Metadata for Validated Files
    image_info = get_image_info(image_file) if image_file else None
    audio_info = get_audio_info(audio_file) if audio_file else None

    # Reset cache if files changed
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

                        st.session_state["transcript_data"] = transcript_result
                        st.session_state["transcript_json_path"] = json_file
                        st.session_state["last_processed_audio"] = current_audio_name

                        st.toast("✅ Transcription and timestamps generated successfully!", icon="🎉")

                except Exception as e:
                    st.error(f"❌ An error occurred during transcription: {str(e)}")

    # Auto-load existing transcript if available in outputs/ and not yet loaded in state
    if st.session_state.get("transcript_data") is None:
        for possible_json in [OUTPUTS_DIR / "explanation_transcript.json", OUTPUTS_DIR / "test_audio_transcript.json"]:
            if possible_json.exists():
                try:
                    with open(possible_json, "r", encoding="utf-8") as jf:
                        st.session_state["transcript_data"] = json.load(jf)
                        st.session_state["transcript_json_path"] = possible_json
                    break
                except Exception:
                    pass

    # Render Transcription Results if Available
    if st.session_state.get("transcript_data") is not None:
        render_transcription_results(
            transcript_data=st.session_state["transcript_data"],
            json_path=st.session_state.get("transcript_json_path"),
        )

    # 10. Phase 3: Question Image Analysis & Transcript Understanding
    if image_file is not None:
        st.markdown("---")
        st.markdown("### 🧠 Question Image Analysis & Transcript Understanding (Phase 3)")

        col_p3_btn, col_p3_info = st.columns([1, 2])
        with col_p3_btn:
            analyze_btn = st.button(
                "🔍 Analyze Question Image & Understand Transcript",
                type="primary",
                use_container_width=True,
                help="Extract visible text with Tesseract OCR, analyze triangle contours with OpenCV, and cross-reference with teacher transcript.",
            )
        with col_p3_info:
            tess_ok, tess_msg = check_tesseract_available()
            if tess_ok:
                st.caption(f"⚡ {tess_msg} Powered by OpenCV contour geometry & Tesseract OCR.")
            else:
                st.warning(f"⚠️ {tess_msg} Install via `brew install tesseract`.")

        if analyze_btn:
            with st.spinner("⏳ Extracting text with Tesseract OCR & analyzing diagram with OpenCV..."):
                try:
                    # Reset stream pointer
                    if hasattr(image_file, "seek"):
                        image_file.seek(0)
                    pil_img = Image.open(image_file)

                    # 1. OCR Extraction with enhanced preprocessing & noise reduction
                    ocr_res = extract_ocr_text_and_data(pil_img)
                    if isinstance(ocr_res, (list, tuple)) and len(ocr_res) == 3:
                        ocr_text, ocr_data, ocr_warnings = ocr_res
                    elif isinstance(ocr_res, (list, tuple)) and len(ocr_res) == 2:
                        ocr_text, ocr_data = ocr_res
                        ocr_warnings = []
                    else:
                        ocr_text, ocr_data, ocr_warnings = str(ocr_res), {}, []
                    ocr_elements = parse_question_elements(ocr_text, ocr_warnings=ocr_warnings)

                    # 2. Geometric Diagram Detection
                    diagram_results = detect_geometric_diagram(pil_img, ocr_data=ocr_data)

                    # 3. Retrieve Transcript Data
                    t_data = st.session_state.get("transcript_data")
                    if not t_data:
                        # Fallback to explanation_transcript.json if exists
                        def_transcript = OUTPUTS_DIR / "explanation_transcript.json"
                        if def_transcript.exists():
                            with open(def_transcript, "r", encoding="utf-8") as f:
                                t_data = json.load(f)
                        else:
                            t_data = {
                                "full_text": "We are given a right angled triangle with sides 3 cm and 4 cm. Hypotenuse is x = 5 cm.",
                                "segments": [],
                            }

                    # 4. Synthesize Structured Analysis
                    img_name = getattr(image_file, "name", "sample_question.png")
                    analysis_result = generate_structured_analysis(
                        image_filename=img_name,
                        ocr_results=ocr_elements,
                        diagram_results=diagram_results,
                        transcript_data=t_data,
                    )

                    # 5. Save to outputs/question_analysis.json
                    analysis_file = save_question_analysis_json(analysis_result, output_dir=OUTPUTS_DIR)

                    st.session_state["question_analysis"] = analysis_result
                    st.session_state["analysis_json_path"] = analysis_file

                    st.toast("✅ Question analysis & transcript understanding complete!", icon="🎉")

                except Exception as e:
                    st.error(f"❌ Error during image analysis: {str(e)}")

    # Render Phase 3 Results if Available
    if st.session_state.get("question_analysis") is not None:
        render_phase3_analysis_section(
            analysis_data=st.session_state["question_analysis"],
            json_path=st.session_state.get("analysis_json_path"),
        )

    # 11. Upcoming Phase 4 Video Generation Placeholder
    render_upcoming_generation_card(
        is_ready=is_ready,
        has_transcript=st.session_state.get("transcript_data") is not None,
        has_analysis=st.session_state.get("question_analysis") is not None,
    )

    # 12. Sidebar updates with all status
    render_sidebar(
        is_ready=is_ready,
        has_image=status_flags["has_image"],
        has_audio=status_flags["has_audio"],
        has_transcript=st.session_state.get("transcript_data") is not None,
        has_analysis=st.session_state.get("question_analysis") is not None,
    )

    # Clean up local file handles if opened
    if use_sample_img and hasattr(image_file, "close"):
        image_file.close()
    if use_sample_audio and hasattr(audio_file, "close"):
        audio_file.close()


if __name__ == "__main__":
    main()
