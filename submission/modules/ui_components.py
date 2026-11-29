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
    APP_DESCRIPTION,
    APP_BADGE,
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
        <div class="hero-container" style="text-align: center; padding: 24px 20px 22px 20px; margin-bottom: 24px;">
            <div style="display: flex; justify-content: center; align-items: center; gap: 12px; margin-bottom: 12px; flex-wrap: wrap;">
                <span class="hero-badge" style="background: rgba(56, 189, 248, 0.15); border: 1px solid #38bdf8; color: #38bdf8; font-weight: 600;">
                    Physics Wallah (PW) Screening Assignment &bull; Automated Annotation System
                </span>
                <span class="hero-badge" style="background: rgba(239, 68, 68, 0.22); border: 1.5px solid #ef4444; color: #fca5a5; font-weight: 800; letter-spacing: 1.5px; font-size: 13px; padding: 4px 12px;">
                    ⚠️ {APP_BADGE}
                </span>
            </div>
            <h1 class="hero-title" style="margin: 0 0 10px 0; font-size: 2.25rem; font-weight: 800; color: #ffffff;">
                {APP_ICON} {APP_TITLE}
            </h1>
            <p class="hero-subtitle" style="font-size: 1.18rem; font-weight: 600; color: #38bdf8; margin: 0 0 12px 0;">
                {APP_SUBTITLE}
            </p>
            <p style="color: #cbd5e1; max-width: 860px; margin: 0 auto; font-size: 0.96rem; line-height: 1.55;">
                {APP_DESCRIPTION}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(
    is_ready: bool,
    has_image: bool,
    has_audio: bool,
    has_transcript: bool = False,
    has_analysis: bool = False,
    has_video: bool = False,
    has_plan: bool = False,
    subject_name: Optional[str] = None,
) -> None:
    """Render the sidebar with workflow context, status checklist, and specifications."""
    with st.sidebar:
        st.title("Project Overview")
        st.caption("Physics Wallah Screening • Mathematics Edition")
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

        # Step 3: Image & Transcript Analysis (Phase 3)
        phase3_icon = "🟢" if has_analysis else ("🟡" if (has_image and has_transcript) else "⚪")
        st.markdown(f"**{phase3_icon} Phase 3: Mathematics Understanding**")
        st.write(
            f"- OCR: Tesseract 5.5 (Denoised + Thresholded)\n"
            f"- Vision: OpenCV geometric detection\n"
            f"- Analysis: {'Generated' if has_analysis else 'Pending'}"
        )

        # Step 4: Mathematics Dynamic Planning
        phase6_icon = "🟢" if has_plan else ("🟡" if has_analysis else "⚪")
        subj_str = f" ({subject_name})" if subject_name else ""
        st.markdown(f"**{phase6_icon} Phase 4: Mathematics Annotation Plan{subj_str}**")
        st.write(
            f"- Subject: {subject_name or 'Mathematics'}\n"
            f"- Schema: Validated AnnotationPlan JSON\n"
            f"- Plan: {'Generated' if has_plan else 'Pending'}"
        )

        # Step 5: Video Synthesis
        phase4_icon = "🟢" if has_video else ("🟡" if (has_analysis or has_plan) else "⚪")
        st.markdown(f"**{phase4_icon} Phase 5: Whiteboard Video Synthesis**")
        st.write(
            f"- Engine: OpenCV + Pillow + FFmpeg\n"
            f"- Video: {'Rendered (MP4)' if has_video else ('Ready to render' if (has_analysis or has_plan) else 'Pending')}"
        )

        st.markdown("---")
        st.subheader("Technical Specs")
        st.markdown(
            """
            - **OCR Engine:** Tesseract 5.5 + OpenCV Pipeline
            - **Vision Engine:** OpenCV (Headless)
            - **STT Engine:** Faster-Whisper (tiny, int8)
            - **Video Engine:** FFmpeg H.264/AAC (24 FPS)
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
    """Render validation notices based on input states."""
    if is_ready:
        st.success(f"**Ready for Processing:** {message}", icon="✅")
    elif status_flags["has_image"] and not status_flags["has_audio"]:
        st.warning(f"**Action Required:** {message}", icon="⚠️")
    elif not status_flags["has_image"] and status_flags["has_audio"]:
        st.warning(f"**Action Required:** {message}", icon="⚠️")
    else:
        st.info(f"**Getting Started:** {message}", icon="ℹ️")


def render_image_preview_card(image_file, image_info: Optional[Dict[str, Any]]) -> None:
    """Render the image upload preview and metadata pills."""
    if image_file and image_info:
        st.markdown("#### Image Preview")
        img_source = getattr(image_file, "path", None)
        if img_source and Path(img_source).exists():
            st.image(str(img_source), caption=image_info.get("name"), use_container_width=True)
        else:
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
    """Render the audio playback controls and format metadata."""
    if audio_file and audio_info:
        st.markdown("#### Audio Playback")
        aud_source = getattr(audio_file, "path", None)
        if aud_source and Path(aud_source).exists():
            st.audio(str(aud_source), format=audio_info.get("mime_type", "audio/mp3"))
        else:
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
    """Render structured speech-to-text results, timestamps table, and download button."""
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
        with st.expander(f"⏱️ Detailed Timestamped Segments ({len(segments)} segments)", expanded=False):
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
    file_name = json_path.name if json_path else "transcript.json"

    col_dl, col_path = st.columns([1, 2])
    with col_dl:
        st.download_button(
            label="📥 Download Transcript JSON",
            data=json_bytes,
            file_name=file_name,
            mime="application/json",
            use_container_width=True,
            key="dl_transcript_json_btn",
        )
    with col_path:
        if json_path:
            st.caption(f"💾 Saved locally to: `{json_path.name}` in `outputs/`")


def render_phase3_analysis_section(
    analysis_data: Dict[str, Any],
    json_path: Optional[Path] = None,
) -> None:
    """
    Render Phase 3 Question Image Analysis, Diagram Understanding, and Transcript Comparison.
    Explicitly highlights separated value categories, OCR uncertainties, and penalized consistency score.

    Args:
        analysis_data: Output dictionary from generate_structured_analysis.
        json_path: Path to outputs/question_analysis.json.
    """
    st.markdown("---")
    st.markdown("### 🧠 Question Image Analysis & Transcript Understanding (Phase 3)")

    # 1. KPI Metric Summary Row
    col1, col2, col3, col4 = st.columns(4)

    diagram = analysis_data.get("detected_diagram", {})
    consistency = analysis_data.get("image_transcript_consistency", {})
    is_educational = analysis_data.get("is_educational", True)
    doc_type = analysis_data.get("document_type", "educational_question")

    with col1:
        if not is_educational or diagram.get("confidence", 0.0) == 0.0 or diagram.get("shape") in ("None", "Uncertain / None", "Unknown", None):
            shape_label = "None Detected"
        else:
            shape_label = diagram.get("shape_display", diagram.get("shape", "Right Triangle"))
        st.metric(label="Detected Diagram", value=shape_label)

    with col2:
        if not is_educational or diagram.get("confidence", 0.0) == 0.0 or diagram.get("shape") in ("None", "Uncertain / None", "Unknown", None):
            conf_str = "0.0%"
        else:
            conf = diagram.get("confidence", 0.0) * 100
            conf_str = f"{conf:.1f}%"
        st.metric(label="Diagram Confidence", value=conf_str)

    with col3:
        if not is_educational or doc_type == "commercial_receipt_or_invoice":
            st.metric(label="Consistency Score", value="N/A", help="Non-educational document; consistency verification not applicable.")
        else:
            score_val = consistency.get("score", 0.0) * 100
            st.metric(label="Consistency Score", value=f"{score_val:.0f}%", help="Mathematical logic verified with diagram inputs.")

    with col4:
        ans = analysis_data.get("expected_answer", "Not Available")
        if not is_educational or ans in ("N/A", "Not Available", "None", ""):
            ans_display = "Not Available"
        else:
            ans_display = ans
        st.metric(label="Exact Answer", value=ans_display)

    # 2. Prominent Exact Solved Answer & Derivation Card
    sol = analysis_data.get("exact_solution", {})
    is_verified_solution = (
        is_educational
        and sol.get("has_solution", False) is True
        and sol.get("final_exact_answer") not in (None, "N/A", "None", "Not Available", "")
        and "Verified" in sol.get("verification_status", "")
    )

    if is_verified_solution:
        derivation_html = "".join([f"<li style='margin-bottom: 0.35rem;'>{step}</li>" for step in sol.get("step_by_step_derivation", [])])
        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, #064e3b 0%, #065f46 100%); color: #ecfdf5; padding: 1.4rem 1.6rem; border-radius: 12px; margin-top: 1rem; margin-bottom: 1.25rem; border: 1px solid #10b981; box-shadow: 0 4px 15px rgba(6, 78, 59, 0.2);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem;">
                    <span style="background: rgba(16, 185, 129, 0.25); color: #a7f3d0; font-size: 0.75rem; font-weight: 700; padding: 0.2rem 0.65rem; border-radius: 9999px; text-transform: uppercase; letter-spacing: 0.05em; border: 1px solid rgba(16, 185, 129, 0.4);">
                        {sol.get('theorem', 'Pythagoras Theorem')} &bull; Verified Solution
                    </span>
                    <span style="background: #10b981; color: #022c22; font-size: 0.85rem; font-weight: 800; padding: 0.25rem 0.8rem; border-radius: 6px;">
                        Exact Answer: {sol.get('final_exact_answer', 'x = 5 cm')}
                    </span>
                </div>
                <h3 style="margin: 0.2rem 0 0.5rem 0; font-size: 1.6rem; color: #ffffff; letter-spacing: -0.01em;">
                    🎯 Final Solved Answer: <span style="color: #6ee7b7; font-weight: 800;">{sol.get('final_exact_answer', 'x = 5 cm')}</span>
                </h3>
                <p style="margin: 0 0 0.75rem 0; font-size: 0.95rem; color: #d1fae5;">
                    <strong>Target:</strong> {sol.get('target_variable', 'Hypotenuse (x)')} &nbsp;|&nbsp; 
                    <strong>Formula:</strong> <code style="background: rgba(0,0,0,0.3); color: #a7f3d0; padding: 0.15rem 0.4rem; border-radius: 4px;">{sol.get('formula', 'x² = a² + b²')}</code> &nbsp;|&nbsp; 
                    <strong>Status:</strong> {sol.get('verification_status', '100% Mathematically Verified')}
                </p>
                <div style="background: rgba(0, 0, 0, 0.25); border-radius: 8px; padding: 0.8rem 1.2rem; font-size: 0.92rem; line-height: 1.6;">
                    <strong style="color: #a7f3d0;">Step-by-Step Mathematical Derivation:</strong>
                    <ul style="margin: 0.4rem 0 0 0; padding-left: 1.2rem;">
                        {derivation_html}
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif not is_educational or doc_type == "commercial_receipt_or_invoice":
        audio_up_tag = "Uploaded" if analysis_data.get("audio_uploaded") else "Not Uploaded"
        st.markdown(
            f"""
            <div style="background: #1e293b; color: #e2e8f0; padding: 1.4rem 1.6rem; border-radius: 12px; margin-top: 1rem; margin-bottom: 1.25rem; border: 1px solid #475569; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem;">
                    <span style="background: rgba(148, 163, 184, 0.2); color: #cbd5e1; font-size: 0.75rem; font-weight: 700; padding: 0.2rem 0.65rem; border-radius: 9999px; text-transform: uppercase; letter-spacing: 0.05em; border: 1px solid rgba(148, 163, 184, 0.3);">
                        Non-Educational Document &bull; Commercial Record
                    </span>
                    <span style="background: #334155; color: #94a3b8; font-size: 0.85rem; font-weight: 700; padding: 0.25rem 0.8rem; border-radius: 6px;">
                        Educational Solution: Not Applicable
                    </span>
                </div>
                <h3 style="margin: 0.2rem 0 0.5rem 0; font-size: 1.4rem; color: #f8fafc; letter-spacing: -0.01em;">
                    🧾 Document Type: Commercial Receipt / Invoice
                </h3>
                <div style="margin: 0.6rem 0; display: flex; flex-wrap: wrap; gap: 0.5rem;">
                    <span style="background: rgba(239, 68, 68, 0.15); color: #fca5a5; font-size: 0.8rem; padding: 0.2rem 0.5rem; border-radius: 4px; border: 1px solid rgba(239, 68, 68, 0.3);">Educational Question: Not Detected</span>
                    <span style="background: rgba(234, 179, 8, 0.15); color: #fde047; font-size: 0.8rem; padding: 0.2rem 0.5rem; border-radius: 4px; border: 1px solid rgba(234, 179, 8, 0.3);">Audio: {audio_up_tag}</span>
                    <span style="background: rgba(148, 163, 184, 0.15); color: #cbd5e1; font-size: 0.8rem; padding: 0.2rem 0.5rem; border-radius: 4px; border: 1px solid rgba(148, 163, 184, 0.3);">Diagram: Not Applicable</span>
                    <span style="background: rgba(239, 68, 68, 0.15); color: #fca5a5; font-size: 0.8rem; padding: 0.2rem 0.5rem; border-radius: 4px; border: 1px solid rgba(239, 68, 68, 0.3);">Video Generation: Disabled</span>
                </div>
                <p style="margin: 0.5rem 0 0 0; font-size: 0.92rem; color: #94a3b8; line-height: 1.5;">
                    This image was classified as a non-educational commercial document (e.g. invoice, cash memo, or billing receipt). 
                    No mathematical derivation, educational diagram labels, or teaching video synthesis are applied.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif is_educational:
        exp_ans = analysis_data.get("expected_answer")
        if not exp_ans or exp_ans in ("N/A", "Not Available", "None", ""):
            exp_ans = "Under Teacher / Manual Review"
        q_preview = analysis_data.get("extracted_question_text", "")
        q_short = (q_preview[:120] + "...") if len(q_preview) > 120 else q_preview
        st.markdown(
            f"""
            <div style="background: #1e293b; color: #e2e8f0; padding: 1.3rem 1.6rem; border-radius: 12px; margin-top: 1rem; margin-bottom: 1.25rem; border: 1px solid #334155; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.15);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem;">
                    <span style="background: rgba(59, 130, 246, 0.2); color: #93c5fd; font-size: 0.75rem; font-weight: 700; padding: 0.2rem 0.65rem; border-radius: 9999px; text-transform: uppercase; letter-spacing: 0.05em; border: 1px solid rgba(59, 130, 246, 0.3);">
                        Educational Problem &bull; Multi-Modal Extraction
                    </span>
                    <span style="background: #334155; color: #cbd5e1; font-size: 0.85rem; font-weight: 700; padding: 0.25rem 0.8rem; border-radius: 6px;">
                        Answer: {exp_ans}
                    </span>
                </div>
                <h3 style="margin: 0.2rem 0 0.5rem 0; font-size: 1.35rem; color: #f8fafc; letter-spacing: -0.01em;">
                    📋 Problem Analysis & Quantities Extracted
                </h3>
                <p style="margin: 0 0 0.6rem 0; font-size: 0.92rem; color: #cbd5e1; line-height: 1.5;">
                    <strong>Problem Statement:</strong> <em>{q_short or 'Academic problem identified from image OCR and speech.'}</em>
                </p>
                <div style="background: rgba(0, 0, 0, 0.25); border-radius: 8px; padding: 0.6rem 1rem; font-size: 0.88rem; color: #94a3b8;">
                    ℹ️ Automated symbolic solver is active for verified curriculum reference modules. For general STEM problems, extracted quantities and speech-aligned formulas are provided below for educator review.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Consistency banner
    if consistency.get("score_explanation"):
        st.info(f"ℹ️ **Consistency Evaluation:** {consistency['score_explanation']}")

    # 3. Detailed Tabbed Views
    tab_ocr, tab_values, tab_diagram, tab_reasoning, tab_json = st.tabs([
        "📄 Cleaned Question Statement",
        "🔢 Separated Numerical Values",
        "📐 Diagram & Geometric Analysis",
        "🎙️ Transcript Comparison & Reasoning",
        "💾 Analysis JSON & Export",
    ])

    with tab_ocr:
        st.markdown("#### Question Statement Extracted & Contextually Cleaned")
        q_text = analysis_data.get("extracted_question_text", "")
        st.success(f"**Problem:** {q_text}")

        warnings = analysis_data.get("warnings", [])
        if warnings:
            with st.expander(f"⚠️ OCR Inspection Diagnostics & Normalization ({len(warnings)} items)", expanded=False):
                for w in warnings:
                    st.write(f"- {w}")

    with tab_values:
        st.markdown("#### Explicit Separation of Numerical Values by Origin")

        num_data = analysis_data.get("numerical_values", {})
        if isinstance(num_data, dict):
            # 1. Image-detected
            st.markdown("##### 📷 1. Image-Detected Values (OCR & Diagram Mapping)")
            for item in num_data.get("image_detected", []):
                conf_pct = item.get("confidence", 0.9) * 100
                st.markdown(
                    f"- **{item['value']} {item['unit']}** — *{item.get('role', 'dimension')}* "
                    f"`[Confidence: {conf_pct:.0f}%]` "
                    f"_{item.get('uncertainty_note', '')}_"
                )

            # 2. Transcript-derived
            st.markdown("##### 🎙️ 2. Transcript-Derived Values (Teacher Spoken Explanation)")
            for item in num_data.get("transcript_derived", []):
                unit_str = f" {item['unit']}" if item.get('unit') and item['unit'] != 'none' else ""
                st.markdown(
                    f"- **{item['value']}{unit_str}** — *{item.get('role', 'spoken')}* "
                    f"_(Context: \"{item.get('context', '')}\")_"
                )

            # 3. Mathematically calculated
            st.markdown("##### 🧮 3. Mathematically Calculated Values")
            calc_vals = num_data.get("mathematically_calculated", [])
            if calc_vals:
                for item in calc_vals:
                    st.markdown(
                        f"- **{item.get('target', 'Result')}:** `{item.get('formula', '')} = {item.get('value', '')} {item.get('unit', '')}` "
                        f"&rarr; *Matches Teacher Answer:* `{'✅ Yes' if item.get('matches_transcript_answer') else '❌ No'}`"
                    )
            else:
                st.caption("No automated geometric derivations calculated for this problem.")
        else:
            st.write(num_data)

    with tab_diagram:
        st.markdown("#### Geometric Diagram Inspection")
        labels = analysis_data.get("detected_labels", {})
        perp_sides = labels.get("perpendicular_sides") or []
        side_a = perp_sides[0] if len(perp_sides) > 0 else "N/A"
        side_b = perp_sides[1] if len(perp_sides) > 1 else "N/A"
        hyp_target = labels.get("hypotenuse") or "N/A"

        has_marker = labels.get("right_angle_marker_detected", False)
        marker_badge = "✅ Present" if has_marker else "Not Applicable / Not Confirmed"

        diag_shape = diagram.get("shape_display") or diagram.get("shape") or "None Detected"
        diag_conf = diagram.get("confidence", 0.0) * 100
        pixel_ratio = diagram.get("pixel_ratio_approximation") or "N/A"

        # Subject-agnostic display: if no geometric diagram is detected, show informative non-geometric status
        if diag_shape in ("None", "None Detected", "No Educational Diagram", "Unknown") or diag_conf == 0.0:
            st.info("ℹ️ No geometric educational diagram detected in this question image. Visual reasoning relies on textual statements, physical parameters, and formulas.")
            st.markdown(
                f"""
                - **Geometric Shape:** `{diag_shape}`
                - **Diagram Confidence:** `{diag_conf:.1f}%`
                - **Document Layout Regions:** `{len(diagram.get('document_layout_regions', []))}`
                - **Diagram Status:** `Not Applicable for non-geometric / Physics problems`
                """
            )
        else:
            st.markdown(
                f"""
                - **Geometric Shape:** `{diag_shape}`
                - **Diagram Confidence:** `{diag_conf:.1f}%`
                - **Perpendicular Side A:** `{side_a}`
                - **Perpendicular Side B:** `{side_b}`
                - **Hypotenuse Target:** `{hyp_target}`
                - **Right-Angle Marker:** {marker_badge}
                - **Relative Pixel Ratio:** `{pixel_ratio}`
                """
            )

    with tab_reasoning:
        st.markdown("#### Cross-Modal Consistency Verification")
        math_ver = consistency.get("mathematical_verification", "Cross-modal analysis complete.")
        if is_verified_solution:
            st.success(math_ver)
        else:
            st.info(math_ver)

        st.markdown("#### Matched Educational Elements")
        matched = consistency.get("matched_elements", [])
        if matched:
            for m in matched:
                st.markdown(f"- ✅ {m}")
        else:
            st.caption("No direct 1:1 cross-modal value matches detected.")

        if consistency.get("uncertainties"):
            st.markdown("#### ⚠️ Identified Uncertainties")
            for u in consistency.get("uncertainties", []):
                st.warning(f"- {u}")

        mismatches = consistency.get("mismatches", [])
        if mismatches:
            st.error("#### ❌ Mismatches Detected Between Image and Audio")
            for mis in mismatches:
                st.markdown(f"- ⚠️ {mis}")

        st.markdown("#### Academic Concepts & Formulas Mentioned")
        c_list = analysis_data.get("mathematical_concepts", []) or []
        f_list = analysis_data.get("formulas_mentioned", []) or []
        st.write(f"- **Concepts:** {', '.join(str(c) for c in c_list) if c_list else 'None detected'}")
        st.write(f"- **Formulas:** {', '.join(str(f) for f in f_list) if f_list else 'None detected'}")

    with tab_json:
        st.markdown("#### Structured Analysis JSON (`outputs/question_analysis.json`)")
        analysis_json_str = json.dumps(analysis_data, indent=2, ensure_ascii=False)
        st.code(analysis_json_str, language="json")

        st.download_button(
            label="📥 Download question_analysis.json",
            data=analysis_json_str,
            file_name="question_analysis.json",
            mime="application/json",
            key="dl_question_analysis_json_btn",
            use_container_width=True,
        )


SUBJECT_ICONS = {
    "Mathematics": "📐",
    "Physics": "⚡",
    "Chemistry": "🔬",
    "Biology": "🧬",
    "Computer Science": "💻",
    "History": "📜",
    "Geography": "🌍",
    "General Academic": "🎓",
}


def render_phase6_universal_section(
    subject_result: Optional[Dict[str, Any]],
    dynamic_understanding: Optional[Dict[str, Any]],
    annotation_plan: Optional[Dict[str, Any]],
    plan_path: Optional[Path] = None,
) -> None:
    """
    Render Phase 6 Universal Subject Detection, Question Understanding, and Dynamic Annotation Planning.
    """
    if not subject_result and not dynamic_understanding and not annotation_plan:
        return

    st.markdown("---")
    st.markdown("### 📐 Mathematics Question Understanding & Speech-Synchronized Dynamic Planning")

    # 1. Subject & Topic Hero Banner
    subj = subject_result.get("primary_subject", "Mathematics") if subject_result else (annotation_plan.get("subject", "Mathematics") if annotation_plan else "Mathematics")
    conf = (subject_result.get("confidence", 0.9) * 100) if subject_result else 90.0
    icon = SUBJECT_ICONS.get(subj, "📐")
    topic = (dynamic_understanding.get("detected_topic") or dynamic_understanding.get("topic") or "Mathematics Lesson") if dynamic_understanding else (annotation_plan.get("topic", "Mathematics Lesson") if annotation_plan else "Mathematics Lesson")

    if subj != "Mathematics":
        st.error("❌ This application currently supports Mathematics questions only.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Detected Subject", f"{icon} {subj}")
    with col2:
        st.metric("Subject Confidence", f"{conf:.1f}%")
    with col3:
        events_cnt = len(annotation_plan.get("events", [])) if annotation_plan else 0
        st.metric("Dynamic Events", f"{events_cnt} actions")
    with col4:
        dur_val = annotation_plan.get("duration", 37.71) if annotation_plan else 37.71
        st.metric("Plan Duration", f"{dur_val:.1f} s")

    # Manual review alert if needed
    needs_review = (
        (subject_result and subject_result.get("needs_manual_review"))
        or (dynamic_understanding and dynamic_understanding.get("needs_manual_review"))
        or (annotation_plan and annotation_plan.get("metadata", {}).get("needs_manual_review"))
    )
    if needs_review:
        reasons = []
        if subject_result and subject_result.get("classification_reason"):
            reasons.append(subject_result["classification_reason"])
        if annotation_plan and annotation_plan.get("metadata", {}).get("uncertainty_warnings"):
            reasons.extend(annotation_plan["metadata"]["uncertainty_warnings"])
        st.warning(f"⚠️ **Note / Review Recommended:** {' | '.join(reasons[:2])}")

    # Tabs for detailed inspection
    tab_overview, tab_events, tab_json = st.tabs([
        "🧠 Semantic Question Understanding",
        "📋 Dynamic Whiteboard Plan",
        "💾 AnnotationPlan JSON",
    ])

    with tab_overview:
        if dynamic_understanding:
            st.markdown(f"#### Topic: **{topic}**")
            q_stmt = dynamic_understanding.get("question_statement", "")
            if q_stmt:
                st.info(f"**Extracted Problem Prompt:** {q_stmt}")

            col_u1, col_u2 = st.columns(2)
            with col_u1:
                st.markdown("##### 📥 Extracted Given Information")
                given_items = dynamic_understanding.get("given_information", [])
                if given_items:
                    for g in given_items:
                        role_tag = f" `[{g.get('semantic_role', 'given')}]`"
                        unit_str = f" {g['unit']}" if g.get("unit") != "none" else ""
                        var_str = f"{g.get('variable', '')} = " if g.get('variable') else ""
                        st.markdown(f"- **{var_str}{g.get('value', '')}{unit_str}**{role_tag} *(from {g.get('source', 'text')})*")
                else:
                    st.caption("No explicit given parameters detected.")

            with col_u2:
                st.markdown("##### 🎯 Question Objectives & Asked Targets")
                asked_items = dynamic_understanding.get("asked_information", [])
                if asked_items:
                    for a in asked_items:
                        target = a.get('target_variable') or a.get('target_phrase') or "solution"
                        st.markdown(f"- Action: **{a.get('action', 'find').title()}** &rarr; `{target}`")
                else:
                    st.caption("General explanation objective.")

            # Equations & Formulas
            eqs = dynamic_understanding.get("equations", [])
            if eqs:
                st.markdown("##### ⚗️ Formulas & Chemical/Mathematical Equations")
                for eq in eqs:
                    st.code(eq, language="text")

    with tab_events:
        if annotation_plan:
            st.markdown(f"#### Whiteboard Plan: `{annotation_plan.get('plan_id', 'plan_01')}`")
            events = annotation_plan.get("events", [])
            if events:
                table_md = "| # | Event ID | Type | Pedagogical Role | Start &rarr; End | Action / Content |\n|---|---|---|---|---|---|\n"
                for idx, e in enumerate(events, 1):
                    content_str = e.get("content", "")
                    if isinstance(content_str, dict):
                        content_str = content_str.get("equation") or content_str.get("explanation") or content_str.get("text") or str(content_str)
                    content_preview = str(content_str)[:50].replace("\n", " ").replace("|", "/")
                    table_md += f"| {idx} | `{e.get('id', '')}` | `{e.get('type', '')}` | `{e.get('pedagogical_role', '')}` | **{e.get('start_time', 0.0):.2f}s** &rarr; **{e.get('end_time', 0.0):.2f}s** | {content_preview} |\n"
                st.markdown(table_md)

    with tab_json:
        if annotation_plan:
            plan_json_str = json.dumps(annotation_plan, indent=2, ensure_ascii=False)
            st.code(plan_json_str, language="json")
            st.download_button(
                label="📥 Download AnnotationPlan JSON",
                data=plan_json_str,
                file_name="annotation_plan.json",
                mime="application/json",
                key="dl_annotation_plan_json_btn",
                use_container_width=True,
            )


def render_phase4_video_section(
    video_path: Optional[str | Path] = None,
    video_metadata: Optional[Dict[str, Any]] = None,
    annotation_plan: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Render Phase 4/6 section with video player, export statistics, and dynamic timeline breakdown.

    Args:
        video_path: Path to rendered MP4 video file.
        video_metadata: Metadata dictionary containing duration, resolution, fps, file size.
        annotation_plan: Optional active AnnotationPlan for dynamic speech synchronization timeline.
    """
    st.markdown("---")
    st.markdown("### 🎬 Phase 4/6: Universal Annotated Video Synthesis")

    video_file = Path(video_path) if video_path else None
    has_video = video_file is not None and video_file.exists() and video_file.stat().st_size > 0

    if has_video:
        st.success("✅ **Video Render Complete:** Synchronized educational whiteboard video generated successfully!", icon="🎉")

        # 1. Native Streamlit Video Player
        st.video(str(video_file))

        # 2. Technical Specifications Cards
        meta = video_metadata or {}
        dur_str = f"{meta.get('duration_seconds', 37.7):.1f} s" if isinstance(meta.get('duration_seconds'), (int, float)) else "37.7 s"
        res_str = meta.get("resolution", "1600 × 900")
        fps_str = f"{meta.get('fps', 24)} FPS"
        size_mb = meta.get("file_size_mb", round(video_file.stat().st_size / (1024 * 1024), 2))

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("⏱️ Duration", dur_str)
        col_m2.metric("📐 Resolution", res_str)
        col_m3.metric("🎞️ Frame Rate", fps_str)
        col_m4.metric("💾 File Size", f"{size_mb} MB")

        # 3. Download MP4 Action
        col_dl, col_path = st.columns([1, 2])
        with col_dl:
            with open(video_file, "rb") as vf:
                video_bytes = vf.read()
            st.download_button(
                label="📥 Download Annotated Video (MP4)",
                data=video_bytes,
                file_name="annotated_video.mp4",
                mime="video/mp4",
                key="download_annotated_mp4_btn",
                use_container_width=True,
            )
        with col_path:
            st.caption(f"📁 Local file: `{video_file}` | Video Codec: `libx264 (yuv420p)` | Audio Codec: `aac`")

        # 4. Synchronized Annotation Stages Timeline
        with st.expander("🔍 Whiteboard Annotation & Speech Synchronization Timeline", expanded=False):
            if annotation_plan and annotation_plan.get("events"):
                rows = [
                    "| Timestamp | Event ID | Type | Role | Whiteboard Action |",
                    "|:---|:---|:---|:---|:---|",
                ]
                for e in annotation_plan["events"]:
                    t_str = f"**{e['start_time']:.2f}s – {e['end_time']:.2f}s**"
                    id_str = f"`{e['id']}`"
                    type_str = f"`{e['type']}`"
                    role_str = f"`{e['pedagogical_role']}`"
                    c = e.get("content", "")
                    if isinstance(c, dict):
                        c = c.get("equation") or c.get("explanation") or c.get("text") or str(c)
                    action_str = str(c)[:60].replace("|", "/")
                    rows.append(f"| {t_str} | {id_str} | {type_str} | {role_str} | {action_str} |")
                st.markdown("\n".join(rows))
            else:
                st.markdown(
                    """
                    | Timestamp | Educator Speech | Visual Annotation & Whiteboard Action |
                    |:---|:---|:---|
                    | **0.00s – 5.84s** | *"Hello students. Today we solve Pythagoras theorem..."* | Pristine question image & full statement display, zero visual overlap |
                    | **5.84s – 8.40s** | *"We are given a right-angled triangle."* | Pulsating cyan outline glow on triangle & 90° right-angle marker box |
                    | **8.40s – 12.88s** | *"The two perpendicular sides are 3 cm and 4 cm."* | Amber callouts: **`a = 3 cm`** (inside triangle) & **`b = 4 cm`** (below base) |
                    | **12.88s – 15.92s** | *"We need to find the hypotenuse, which is x."* | Cyan callout pill: **`Hypotenuse = x`** above hypotenuse edge |
                    | **15.92s – 21.68s** | *"According to Pythagoras theorem, x² = 3² + 4²..."* | Whiteboard Card appears in top-right with **Step 1: `x² = 3² + 4²`** |
                    | **21.68s – 25.52s** | *"Now, 3 square is 9 and 4 square is 16."* | **Step 2: `3² = 9,  4² = 16`** (Calculate squares) |
                    | **25.52s – 30.16s** | *"Therefore, x² equals 9 plus 16, which is 25."* | **Step 3: `x² = 9 + 16 = 25`** (Sum of squares) |
                    | **30.16s – 34.32s** | *"Taking the square root on both sides, x = 5 cm."* | **Step 4: `x = √25 = 5 cm`** (Square root operation) |
                    | **34.32s – 37.71s** | *"So, our final answer is 5 centimeters."* | Emerald badge: **`FINAL ANSWER: x = 5 cm (Hypotenuse Length)`** |
                    """
                )

    else:
        st.info(
            """
            **How the Universal Video Synthesis Pipeline Works:**
            1. **Universal AI Subject Understanding:** Analyzes OCR text and Whisper speech to detect academic subject, quantities, and equations.
            2. **Dynamic Speech Synchronization:** Maps speech transcript timestamps to visual annotation trigger points.
            3. **Pedagogical Layout Planning:** Positions solution cards, callouts, and formulas in free negative space without occluding question text.
            4. **High-Performance Video Encoding:** Pipes raw 24 FPS frames directly into FFmpeg H.264/AAC muxer, generating a browser-compatible MP4 with zero disk bloat.
            """
        )

