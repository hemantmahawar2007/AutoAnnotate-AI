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
import hashlib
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
    save_image_safely,
    VirtualUploadedFile,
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
import importlib
import modules.subject_classifier as mod_sc
import modules.dynamic_question_understanding as mod_dqu
import modules.dynamic_annotation_planner as mod_dap
import modules.video_generator as mod_vg
importlib.reload(mod_sc)
importlib.reload(mod_dqu)
importlib.reload(mod_dap)
importlib.reload(mod_vg)

from modules.transcript_understanding import (
    generate_structured_analysis,
    save_question_analysis_json,
)
from modules.subject_classifier import detect_subject
from modules.dynamic_question_understanding import analyze_question_dynamic
from modules.dynamic_annotation_planner import plan_annotations_dynamically
from modules.annotation_schema import save_annotation_plan, load_annotation_plan
from modules.video_generator import generate_annotated_video, get_audio_duration_seconds
from modules.ui_components import (
    load_css,
    render_header,
    render_sidebar,
    render_validation_status,
    render_image_preview_card,
    render_audio_player_card,
    render_transcription_results,
    render_phase3_analysis_section,
    render_phase4_video_section,
    render_phase6_universal_section,
)



def compute_file_fingerprint(uploaded_file) -> str | None:
    """Compute a deterministic hash fingerprint for an uploaded file or local path."""
    if uploaded_file is None:
        return None
    try:
        if hasattr(uploaded_file, "getvalue"):
            content = uploaded_file.getvalue()
            return hashlib.sha256(content).hexdigest()
        elif hasattr(uploaded_file, "read"):
            pos = uploaded_file.tell() if hasattr(uploaded_file, "tell") else 0
            content = uploaded_file.read()
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(pos)
            return hashlib.sha256(content).hexdigest()
        elif isinstance(uploaded_file, (str, Path)):
            p = Path(uploaded_file)
            if p.exists():
                with open(p, "rb") as f:
                    return hashlib.sha256(f.read()).hexdigest()
        elif hasattr(uploaded_file, "name"):
            return f"{uploaded_file.name}_{getattr(uploaded_file, 'size', 0)}"
    except Exception:
        return getattr(uploaded_file, "name", str(uploaded_file))
    return None


def init_session_state() -> None:
    """Initialize persistent session state keys across re-runs. Strictly isolates runs without stale disk auto-loading."""
    defaults = {
        "transcript_data": None,
        "transcript_json_path": None,
        "saved_audio_path": None,
        "saved_image_path": None,
        "last_processed_audio": None,
        "question_analysis": None,
        "analysis_json_path": None,
        "generated_video_path": None,
        "video_metadata": None,
        "subject_result": None,
        "dynamic_understanding": None,
        "annotation_plan": None,
        "annotation_plan_path": None,
        "active_image_fp": None,
        "active_audio_fp": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def main() -> None:
    """Main application routine."""
    # 1. Page Configuration
    st.set_page_config(
        page_title=f"{APP_TITLE} - Video Annotation Synthesis",
        page_icon=APP_ICON,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()

    # 2. Inject custom CSS
    load_css()

    # 3. Top Banner Header
    render_header()

    # 4. Input Mode & Presets
    st.markdown("### 📌 Select Input Mode")
    preset_choice = st.radio(
        label="Select a pre-loaded mathematics sample or upload custom files:",
        options=[
            "📁 Custom Upload (Upload ANY Mathematics Question Image + Audio)",
            "📐 Benchmark 1: Geometry / Pythagoras Theorem (3-4-x Right Triangle)",
            "🔢 Benchmark 2: Algebra / Logarithmic Equation (log₂(x) + log₂(x-2) = 3)",
            "⚡ Benchmark 3: Algebra / Linear Equation (2x + 6 = 16)",
        ],
        index=0,
        horizontal=True,
        key="preset_mode_selector",
    )

    image_file = None
    audio_file = None
    use_sample_img = False
    use_sample_audio = False

    b1_img = Path("sample_data/sample_question.png") if Path("sample_data/sample_question.png").exists() else Path("sample_question.png")
    b1_aud = Path("sample_data/explanation.wav") if Path("sample_data/explanation.wav").exists() else Path("explanation.wav")

    b2_img = Path("sample_data/math_logarithm_sample.png")
    b2_aud = Path("sample_data/math_logarithm_explanation.mp3")

    b3_img = Path("sample_data/math_algebra_sample.png")
    b3_aud = Path("sample_data/math_algebra_explanation.wav")

    if preset_choice == "📐 Benchmark 1: Geometry / Pythagoras Theorem (3-4-x Right Triangle)":
        if b1_img.exists():
            image_file = VirtualUploadedFile(b1_img, "image/png")
            use_sample_img = True
        if b1_aud.exists():
            audio_file = VirtualUploadedFile(b1_aud, "audio/wav")
            use_sample_audio = True
    elif preset_choice == "🔢 Benchmark 2: Algebra / Logarithmic Equation (log₂(x) + log₂(x-2) = 3)":
        if b2_img.exists():
            image_file = VirtualUploadedFile(b2_img, "image/png")
            use_sample_img = True
        if b2_aud.exists():
            audio_file = VirtualUploadedFile(b2_aud, "audio/mp3")
            use_sample_audio = True
    elif preset_choice == "⚡ Benchmark 3: Algebra / Linear Equation (2x + 6 = 16)":
        if b3_img.exists():
            image_file = VirtualUploadedFile(b3_img, "image/png")
            use_sample_img = True
        if b3_aud.exists():
            audio_file = VirtualUploadedFile(b3_aud, "audio/wav")
            use_sample_audio = True
    else:
        # Custom upload mode
        col_img, col_audio = st.columns(2, gap="large")
        with col_img:
            st.subheader("1. Mathematics Question Image")
            st.caption(f"Supported formats: {', '.join([ext.upper() for ext in ALLOWED_IMAGE_EXTENSIONS])}")
            image_file = st.file_uploader(
                label="Upload mathematics question image",
                type=ALLOWED_IMAGE_EXTENSIONS,
                key="image_uploader",
                help="Upload a geometry diagram, arithmetic problem, textbook excerpt, or formula statement.",
            )

        with col_audio:
            st.subheader("2. Teacher's Explanation Audio")
            st.caption(f"Supported formats: {', '.join([ext.upper() for ext in ALLOWED_AUDIO_EXTENSIONS])}")
            audio_file = st.file_uploader(
                label="Upload explanation audio",
                type=ALLOWED_AUDIO_EXTENSIONS,
                key="audio_uploader",
                help="Upload the audio recording of the teacher explaining the mathematical solution.",
            )

    # 5. Extract Metadata for Validated Files
    image_info = get_image_info(image_file) if image_file else None
    audio_info = get_audio_info(audio_file) if audio_file else None

    # Track Input Fingerprints & Strict Session Invalidation
    current_img_fp = compute_file_fingerprint(image_file)
    current_aud_fp = compute_file_fingerprint(audio_file)

    # Invalidate image-dependent analysis if image changed or removed
    if current_img_fp != st.session_state.get("active_image_fp"):
        st.session_state["active_image_fp"] = current_img_fp
        st.session_state["saved_image_path"] = None
        st.session_state["question_analysis"] = None
        st.session_state["analysis_json_path"] = None
        st.session_state["subject_result"] = None
        st.session_state["dynamic_understanding"] = None
        st.session_state["annotation_plan"] = None
        st.session_state["annotation_plan_path"] = None
        st.session_state["generated_video_path"] = None
        st.session_state["video_metadata"] = None

    # Invalidate audio-dependent analysis if audio changed or removed
    if current_aud_fp != st.session_state.get("active_audio_fp"):
        st.session_state["active_audio_fp"] = current_aud_fp
        st.session_state["saved_audio_path"] = None
        st.session_state["transcript_data"] = None
        st.session_state["transcript_json_path"] = None
        st.session_state["last_processed_audio"] = None
        st.session_state["dynamic_understanding"] = None
        st.session_state["annotation_plan"] = None
        st.session_state["annotation_plan_path"] = None
        st.session_state["generated_video_path"] = None
        st.session_state["video_metadata"] = None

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

    # 1-Click End-to-End Pipeline Card
    if is_ready:
        st.markdown("---")
        st.markdown(
            """
            <div style="background: linear-gradient(135deg, rgba(14, 165, 233, 0.12) 0%, rgba(99, 102, 241, 0.12) 100%);
                        border: 1px solid rgba(56, 189, 248, 0.4); border-radius: 12px; padding: 18px 24px; margin-bottom: 20px;">
                <h3 style="margin: 0 0 6px 0; color: #38bdf8;">⚡ 1-Click End-to-End Video Synthesis</h3>
                <p style="margin: 0; color: #cbd5e1; font-size: 14px;">
                    Execute the complete pipeline in one single action: Faster-Whisper Speech Transcription → OpenCV Spatial Geometry Analysis → Pedagogical Handwriting Alignment → 24 FPS Whiteboard Video Muxing.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        one_click_btn = st.button(
            "🚀 1-Click AutoAnnotate: Generate Complete Video",
            type="primary",
            use_container_width=True,
            key="one_click_run_btn",
            help="Execute all phases automatically and synthesize the finished educational video.",
        )

        if one_click_btn:
            prog = st.progress(0)
            status_text = st.empty()

            try:
                # 1. Save Assets Safely
                status_text.caption("⏳ [1/4] Securing uploaded assets...")
                prog.progress(10)
                if hasattr(image_file, "path") and Path(image_file.path).exists():
                    resolved_img = Path(image_file.path)
                else:
                    saved_img, _ = save_image_safely(image_file, destination_dir=UPLOADS_DIR)
                    resolved_img = Path(saved_img)

                if hasattr(audio_file, "path") and Path(audio_file.path).exists():
                    resolved_aud = Path(audio_file.path)
                else:
                    saved_aud, _ = save_audio_safely(audio_file, destination_dir=UPLOADS_DIR)
                    resolved_aud = Path(saved_aud)

                st.session_state["saved_image_path"] = resolved_img
                st.session_state["saved_audio_path"] = resolved_aud

                # 2. Transcribe Audio
                status_text.caption("🎙️ [2/4] Transcribing spoken teacher explanation with Faster-Whisper...")
                prog.progress(30)
                t_result = transcribe_audio(resolved_aud, model_size="tiny", device="cpu", compute_type="int8")
                t_json = save_transcript_json(t_result, output_dir=OUTPUTS_DIR, base_name=resolved_aud.stem)
                st.session_state["transcript_data"] = t_result
                st.session_state["transcript_json_path"] = t_json

                # 3. Vision & Layout Understanding
                status_text.caption("🧠 [3/4] Analyzing mathematics question image layout, OCR, and diagram bounds...")
                prog.progress(55)
                ocr_res = extract_ocr_text_and_data(resolved_img)
                if isinstance(ocr_res, (list, tuple)) and len(ocr_res) == 3:
                    ocr_text, ocr_data, ocr_warnings = ocr_res
                elif isinstance(ocr_res, (list, tuple)) and len(ocr_res) == 2:
                    ocr_text, ocr_data = ocr_res
                    ocr_warnings = []
                else:
                    ocr_text, ocr_data, ocr_warnings = str(ocr_res), {}, []
                ocr_elements = parse_question_elements(ocr_text, ocr_warnings=ocr_warnings)

                subj_info = detect_subject(ocr_text=ocr_text, transcript_text=t_result.get("full_text", ""))
                st.session_state["subject_result"] = subj_info

                if subj_info.get("primary_subject") != "Mathematics":
                    prog.empty()
                    status_text.empty()
                    detected_s = subj_info.get("primary_subject", "Unknown")
                    st.error(f"❌ The uploaded question is identified as {detected_s}. This application currently supports Mathematics questions only.")
                    return

                if subj_info.get("modal_divergence", False):
                    prog.empty()
                    status_text.empty()
                    img_s = subj_info.get("image_subject", "Physics")
                    aud_s = subj_info.get("audio_subject", "Mathematics")
                    st.error(
                        f"❌ Modal Conflict Detected: The question image is {img_s}, but the explanation audio discusses {aud_s}. "
                        f"Video generation is blocked because image and audio must match."
                    )
                    return

                diag_info = detect_geometric_diagram(resolved_img, ocr_data=ocr_data, ocr_text=ocr_text)
                is_doc_educational = subj_info.get("primary_subject") not in ("Non-Educational Document", "Unknown / Needs Review")
                doc_type = subj_info.get("document_type", "educational_question")

                q_analysis = generate_structured_analysis(
                    image_filename=resolved_img.name,
                    ocr_results=ocr_elements,
                    diagram_results=diag_info,
                    transcript_data=t_result,
                    is_educational=is_doc_educational,
                    document_type=doc_type,
                )
                q_analysis["audio_uploaded"] = True
                analysis_json = save_question_analysis_json(q_analysis, output_dir=OUTPUTS_DIR)
                st.session_state["question_analysis"] = q_analysis
                st.session_state["analysis_json_path"] = analysis_json

                # 4. Dynamic Whiteboard Planning
                status_text.caption("📝 [4/4] Constructing speech-synchronized handwriting annotation events...")
                prog.progress(70)
                qu = analyze_question_dynamic(
                    ocr_text=ocr_text,
                    transcript_data=t_result,
                    image_input=resolved_img,
                    ocr_data=ocr_data,
                    diagram_results=diag_info,
                )
                st.session_state["dynamic_understanding"] = qu

                try:
                    with Image.open(resolved_img) as pil_test:
                        w_img, h_img = pil_test.size
                except Exception:
                    w_img = image_info.get("width", 1600) if image_info else 1600
                    h_img = image_info.get("height", 900) if image_info else 900
                dyn_plan = plan_annotations_dynamically(
                    image_analysis=q_analysis,
                    question_understanding=qu,
                    transcript_data=t_result,
                    canvas_w=w_img,
                    canvas_h=h_img,
                )
                plan_file = OUTPUTS_DIR / "annotation_plan.json"
                save_annotation_plan(dyn_plan, plan_file)
                st.session_state["annotation_plan"] = dyn_plan
                st.session_state["annotation_plan_path"] = plan_file

                # 5. Video Synthesis
                def on_syn_prog(f_val, f_msg):
                    p_val = min(100, max(70, int(70 + f_val * 30)))
                    prog.progress(p_val)
                    status_text.caption(f"🎬 [Rendering] {f_msg}")

                out_mp4 = OUTPUTS_DIR / "annotated_video.mp4"
                v_stats = generate_annotated_video(
                    image_path=resolved_img,
                    audio_path=resolved_aud,
                    transcript_path=t_json,
                    analysis_path=analysis_json,
                    output_mp4_path=out_mp4,
                    fps=24,
                    progress_callback=on_syn_prog,
                    annotation_plan=dyn_plan,
                )
                st.session_state["generated_video_path"] = v_stats["output_path"]
                st.session_state["video_metadata"] = v_stats

                prog.progress(100)
                status_text.empty()
                prog.empty()
                st.toast("🎉 Complete annotated educational video synthesized!", icon="🎬")
                st.rerun()

            except Exception as e:
                prog.empty()
                status_text.empty()
                st.error(f"❌ Error during 1-click video generation: {str(e)}")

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
                        st.session_state["last_processed_audio"] = current_aud_fp

                        st.toast("✅ Transcription and timestamps generated successfully!", icon="🎉")

                except Exception as e:
                    st.error(f"❌ An error occurred during transcription: {str(e)}")

    # Render Transcription Results if Available
    if st.session_state.get("transcript_data") is not None:
        render_transcription_results(
            transcript_data=st.session_state["transcript_data"],
            json_path=st.session_state.get("transcript_json_path"),
        )
    elif audio_file is None and not use_sample_audio:
        st.markdown("---")
        st.markdown("### 🎙️ Speech-to-Text Processing (Phase 2)")
        st.info("ℹ️ Teacher explanation audio not uploaded. Upload an audio recording above to transcribe speech.")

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
                help="Extract visible text with Tesseract OCR, analyze contours with OpenCV, and cross-reference with teacher transcript.",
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

                    # 2. Geometric Diagram Detection (with semantic context & layout separation)
                    diagram_results = detect_geometric_diagram(pil_img, ocr_data=ocr_data, ocr_text=ocr_text)

                    # 3. Retrieve Transcript Data (Strict isolation - zero stale disk fallback)
                    t_data = st.session_state.get("transcript_data")
                    if not t_data:
                        t_data = {
                            "full_text": "",
                            "segments": [],
                        }

                    # 4. Subject Detection & Document Validation
                    subject_result = detect_subject(ocr_text=ocr_text, transcript_text=t_data)
                    st.session_state["subject_result"] = subject_result

                    if subject_result.get("primary_subject") != "Mathematics":
                        st.warning(f"⚠️ This application currently supports Mathematics questions only. (Detected: {subject_result.get('primary_subject')})")
                    if subject_result.get("modal_divergence"):
                        st.error(f"❌ Modal Conflict Detected: Question image is {subject_result.get('image_subject', 'Physics')}, but audio discusses {subject_result.get('audio_subject', 'Mathematics')}.")

                    is_doc_educational = subject_result.get("primary_subject") not in ("Non-Educational Document", "Unknown / Needs Review")
                    doc_type = subject_result.get("document_type", "educational_question")

                    # 5. Synthesize Structured Analysis
                    img_name = getattr(image_file, "name", "sample_question.png")
                    analysis_result = generate_structured_analysis(
                        image_filename=img_name,
                        ocr_results=ocr_elements,
                        diagram_results=diagram_results,
                        transcript_data=t_data,
                        is_educational=is_doc_educational,
                        document_type=doc_type,
                    )
                    analysis_result["audio_uploaded"] = bool(audio_file is not None or use_sample_audio or st.session_state.get("saved_audio_path"))

                    # Save to outputs/question_analysis.json
                    analysis_file = save_question_analysis_json(analysis_result, output_dir=OUTPUTS_DIR)

                    st.session_state["question_analysis"] = analysis_result
                    st.session_state["analysis_json_path"] = analysis_file

                    # 6. Phase 6: Dynamic Question Understanding
                    import inspect
                    sig = inspect.signature(analyze_question_dynamic)
                    dyn_kwargs = {
                        "image": pil_img,
                        "ocr_text": ocr_text,
                        "transcript": t_data,
                        "ocr_data": ocr_data,
                        "subject": subject_result["primary_subject"],
                    }
                    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                    if "question_analysis" in sig.parameters or has_varkw:
                        dyn_kwargs["question_analysis"] = analysis_result
                    if "diagram_results" in sig.parameters or has_varkw:
                        dyn_kwargs["diagram_results"] = diagram_results

                    dyn_understanding = analyze_question_dynamic(**dyn_kwargs)
                    st.session_state["dynamic_understanding"] = dyn_understanding
                    dyn_file = OUTPUTS_DIR / "question_understanding.json"
                    with open(dyn_file, "w", encoding="utf-8") as df:
                        json.dump(dyn_understanding, df, indent=2, ensure_ascii=False)

                    # 7. Phase 6: Dynamic Annotation Planning
                    audio_dur = 10.0
                    if st.session_state.get("saved_audio_path"):
                        audio_dur = get_audio_duration_seconds(st.session_state["saved_audio_path"])
                    elif t_data.get("duration"):
                        audio_dur = float(t_data["duration"])
                    elif t_data.get("segments"):
                        audio_dur = float(t_data["segments"][-1].get("end", 10.0))

                    dyn_plan = plan_annotations_dynamically(
                        question_understanding=dyn_understanding,
                        transcript_segments=t_data.get("segments", []),
                        total_duration=audio_dur,
                        canvas_dimensions=(1600, 900),
                    )
                    plan_file = OUTPUTS_DIR / "annotation_plan.json"
                    save_annotation_plan(dyn_plan, plan_file)

                    st.session_state["annotation_plan"] = dyn_plan
                    st.session_state["annotation_plan_path"] = plan_file

                    st.toast("✅ Universal question understanding & dynamic plan generated!", icon="🎉")

                except Exception as e:
                    st.error(f"❌ Error during image analysis: {str(e)}")

    # Render Phase 3 Results if Available
    if st.session_state.get("question_analysis") is not None:
        render_phase3_analysis_section(
            analysis_data=st.session_state["question_analysis"],
            json_path=st.session_state.get("analysis_json_path"),
        )

    # Render Phase 6 Universal Subject Understanding & Dynamic Plan if Available
    if st.session_state.get("annotation_plan") is not None or st.session_state.get("dynamic_understanding") is not None:
        render_phase6_universal_section(
            subject_result=st.session_state.get("subject_result"),
            dynamic_understanding=st.session_state.get("dynamic_understanding"),
            annotation_plan=st.session_state.get("annotation_plan"),
            plan_path=st.session_state.get("annotation_plan_path"),
        )

    # 11. Phase 4 / 6: Automated Video Annotation Pipeline
    has_audio_input = (audio_file is not None or use_sample_audio)
    has_transcript = st.session_state.get("transcript_data") is not None
    active_subject = (
        st.session_state.get("subject_result", {}).get("primary_subject")
        if st.session_state.get("subject_result") else "Mathematics"
    )
    is_mathematics = (active_subject == "Mathematics")
    is_educational = (
        active_subject not in ("Non-Educational Document", "Unknown / Needs Review")
        if st.session_state.get("subject_result") else True
    )
    has_modal_conflict = (
        st.session_state.get("subject_result", {}).get("modal_divergence", False)
        if st.session_state.get("subject_result") else False
    )

    can_synthesize = is_ready and has_audio_input and has_transcript and is_mathematics and is_educational and not has_modal_conflict
    has_existing_video = st.session_state.get("generated_video_path") is not None

    st.markdown("---")
    st.markdown("### 🎬 Mathematics Whiteboard Video Synthesis")

    col_v_btn, col_v_info = st.columns([1, 2])
    with col_v_btn:
        btn_label = "🔄 Re-generate Annotated Video" if has_existing_video else "🎬 Generate Annotated Video"
        generate_video_btn = st.button(
            btn_label,
            type="primary",
            use_container_width=True,
            disabled=not can_synthesize,
            help="Render 24 FPS whiteboard video with synchronized annotations, equation steps, and audio.",
        )

    with col_v_info:
        if has_modal_conflict:
            img_s = st.session_state.get("subject_result", {}).get("image_subject", "Physics")
            aud_s = st.session_state.get("subject_result", {}).get("audio_subject", "Mathematics")
            st.error(f"❌ Modal Conflict Detected: Question image is {img_s}, but explanation audio is {aud_s}. Video generation is blocked for mismatched content.")
        elif not is_mathematics:
            st.error(f"❌ This application currently supports Mathematics questions only. (Detected: {active_subject})")
        elif not is_educational:
            st.error("❌ Whiteboard video synthesis cannot be generated for non-educational documents (billing receipts, invoices, slips). Please upload a mathematics problem statement.")
        elif not has_audio_input or not has_transcript:
            st.warning("⚠️ Teacher explanation audio recording and speech transcript are required. Please upload audio and complete Phase 2 transcription.")
        elif can_synthesize:
            st.caption("⚡ Ready for video generation! FFmpeg rawvideo pipe muxes H.264 video with AAC audio locally at 24 FPS.")
        else:
            st.warning("⚠️ Complete Phase 1 inputs and Phase 2 transcription first to enable video generation.")

    if generate_video_btn and can_synthesize:
        progress_bar = st.progress(0)
        status_caption = st.empty()

        def on_video_progress(fraction: float, message: str) -> None:
            pct = min(100, max(0, int(fraction * 100)))
            progress_bar.progress(pct)
            status_caption.caption(f"⚡ {message}")

        try:
            if not is_mathematics or has_modal_conflict:
                st.error("❌ Video generation blocked: Question must be Mathematics and audio explanation must match.")
                st.stop()

            # 1. Resolve Image Path
            if st.session_state.get("saved_image_path"):
                resolved_img_path = Path(st.session_state["saved_image_path"])
            elif hasattr(image_file, "path") and Path(image_file.path).exists():
                resolved_img_path = Path(image_file.path)
            elif image_file is not None:
                saved_img, _ = save_image_safely(image_file, destination_dir=UPLOADS_DIR)
                resolved_img_path = Path(saved_img) if saved_img else None
            else:
                resolved_img_path = None

            if resolved_img_path is None or not resolved_img_path.exists():
                st.error("❌ Valid question image is required for video synthesis.")
                st.stop()

            # 2. Resolve Audio Path
            if st.session_state.get("saved_audio_path"):
                resolved_audio_path = Path(st.session_state["saved_audio_path"])
            elif hasattr(audio_file, "path") and Path(audio_file.path).exists():
                resolved_audio_path = Path(audio_file.path)
            elif audio_file is not None:
                saved_aud, _ = save_audio_safely(audio_file, destination_dir=UPLOADS_DIR)
                resolved_audio_path = Path(saved_aud) if saved_aud else None
            else:
                resolved_audio_path = None

            if resolved_audio_path is None or not resolved_audio_path.exists():
                st.error("❌ Valid teacher explanation audio is strictly required for video synthesis.")
                st.stop()

            # 3. Resolve Transcript Path
            resolved_transcript_path = st.session_state.get("transcript_json_path")
            if resolved_transcript_path is None or not Path(resolved_transcript_path).exists():
                st.error("❌ Valid speech transcript is strictly required for video synthesis.")
                st.stop()

            # 4. Resolve Question Analysis Path
            resolved_analysis_path = st.session_state.get("analysis_json_path")
            if resolved_analysis_path is None or not Path(resolved_analysis_path).exists():
                st.error("❌ Question analysis is required. Please analyze the question image in Phase 3 first.")
                st.stop()

            output_mp4_file = OUTPUTS_DIR / "annotated_video.mp4"

            # 5. Resolve Universal Dynamic Annotation Plan (Phase 6)
            active_plan = st.session_state.get("annotation_plan")

            # Execute Video Synthesis
            video_stats = generate_annotated_video(
                image_path=resolved_img_path,
                audio_path=resolved_audio_path,
                transcript_path=resolved_transcript_path,
                analysis_path=resolved_analysis_path,
                output_mp4_path=output_mp4_file,
                fps=24,
                progress_callback=on_video_progress,
                annotation_plan=active_plan,
            )

            st.session_state["generated_video_path"] = video_stats["output_path"]
            st.session_state["video_metadata"] = video_stats

            status_caption.empty()
            progress_bar.empty()
            st.toast("🎉 Annotated video synthesized successfully!", icon="🎬")

        except Exception as e:
            progress_bar.empty()
            status_caption.empty()
            st.error(f"❌ Error during video synthesis: {str(e)}")

    # Render Phase 4 Video Player & Specs
    render_phase4_video_section(
        video_path=st.session_state.get("generated_video_path"),
        video_metadata=st.session_state.get("video_metadata"),
        annotation_plan=st.session_state.get("annotation_plan"),
    )

    # 12. Sidebar updates with all status
    active_subj = (
        st.session_state.get("subject_result", {}).get("primary_subject")
        if st.session_state.get("subject_result")
        else (st.session_state.get("annotation_plan", {}).get("subject") if st.session_state.get("annotation_plan") else None)
    )
    render_sidebar(
        is_ready=is_ready,
        has_image=status_flags["has_image"],
        has_audio=status_flags["has_audio"],
        has_transcript=st.session_state.get("transcript_data") is not None,
        has_analysis=st.session_state.get("question_analysis") is not None,
        has_video=st.session_state.get("generated_video_path") is not None,
        has_plan=st.session_state.get("annotation_plan") is not None,
        subject_name=active_subj,
    )


    # Clean up local file handles if opened
    if hasattr(image_file, "close"):
        try:
            image_file.close()
        except Exception:
            pass
    if hasattr(audio_file, "close"):
        try:
            audio_file.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
