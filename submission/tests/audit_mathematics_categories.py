"""
End-to-end Audit Script for Mathematics Categories.
Tests:
1. Algebra (2x + 6 = 16)
2. Quadratic Equations (x² - 5x + 6 = 0)
3. Geometry (Triangle Area)
4. Trigonometry (sin(30°) + cos(60°))
5. Calculus Differentiation (d/dx [x² + 3x])
6. Calculus Integration (∫ 2x dx)
7. Coordinate Geometry (Distance between points)
+ Pythagoras Benchmark
"""
import os
import sys
import json
import subprocess
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.file_handler import get_image_info, get_audio_info, validate_inputs
from modules.transcription import transcribe_audio, save_transcript_json
from modules.image_analysis import extract_ocr_text_and_data
from modules.subject_classifier import detect_subject
from modules.dynamic_question_understanding import analyze_question_dynamic
from modules.dynamic_annotation_planner import plan_annotations_dynamically
from modules.annotation_schema import save_annotation_plan
from modules.video_generator import generate_annotated_video


def run_single_category_audit(case_id: str, img_path: Path, aud_path: Path) -> dict:
    print(f"\n=======================================================")
    print(f"AUDITING: {case_id}")
    print(f"=======================================================")
    out_mp4 = BASE_DIR / "outputs" / f"audit_{case_id}.mp4"
    out_dir = out_mp4.parent

    # 1. Inputs
    img_info = get_image_info(img_path)
    aud_info = get_audio_info(aud_path)
    is_ready, val_msg, _ = validate_inputs(img_path, aud_path)
    assert is_ready, f"Inputs not ready: {val_msg}"

    # 2. Transcribe
    t_data = transcribe_audio(aud_path, model_size="tiny", device="cpu", compute_type="int8")
    t_json = save_transcript_json(t_data, output_dir=out_dir, base_name=aud_path.stem)
    speech_text = t_data.get("full_text", "")

    # 3. OCR and Question Understanding
    ocr_res = extract_ocr_text_and_data(img_path)
    ocr_text = ocr_res[0] if isinstance(ocr_res, (list, tuple)) else str(ocr_res)
    ocr_data = ocr_res[1] if isinstance(ocr_res, (list, tuple)) and len(ocr_res) > 1 else None

    qu = analyze_question_dynamic(
        ocr_text=ocr_text,
        transcript_data=t_data,
        image_input=img_path,
        ocr_data=ocr_data,
    )
    subj_data = detect_subject(ocr_text=ocr_text, transcript_text=speech_text)
    primary_subject = subj_data.get("primary_subject", "")
    detected_topic = qu.get("detected_topic", "")
    equations = qu.get("equations", [])
    expected_answer = qu.get("expected_answer", "")

    # 4. Annotation Planning
    plan = plan_annotations_dynamically(
        image_analysis={"subject": primary_subject, "ocr_text": ocr_text},
        question_understanding=qu,
        transcript_data=t_data,
        canvas_w=img_info["width"],
        canvas_h=img_info["height"],
    )
    plan_file = out_dir / f"audit_{case_id}_plan.json"
    save_annotation_plan(plan, plan_file)

    events = plan.get("events", [])
    event_types = [e["type"] for e in events]
    event_roles = [e.get("pedagogical_role") for e in events]

    # Verify NO Pythagoras contamination in unrelated questions
    is_actual_pythagoras = "pythagoras" in case_id.lower()
    has_pythagoras_contamination = False
    if not is_actual_pythagoras:
        plan_str = json.dumps(plan).lower()
        if "a² + b² = c²" in plan_str or "3² + 4²" in plan_str or "evt_04_hypotenuse" in plan_str or "hypotenuse = x" in plan_str:
            has_pythagoras_contamination = True

    # 5. Render Video
    v_stats = generate_annotated_video(
        image_path=img_path,
        audio_path=aud_path,
        transcript_path=t_json,
        analysis_path=plan_file,
        output_mp4_path=out_mp4,
        fps=24,
        annotation_plan=plan,
    )

    # 6. Verify Playability via ffmpeg null muxer
    ff_res = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out_mp4), "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    is_playable = (ff_res.returncode == 0 and len(ff_res.stderr.strip()) == 0)

    result = {
        "case_id": case_id,
        "primary_subject": primary_subject,
        "is_mathematics": (primary_subject == "Mathematics"),
        "detected_topic": detected_topic,
        "equations_count": len(equations),
        "equations": equations[:4],
        "expected_answer": expected_answer,
        "events_count": len(events),
        "has_pythagoras_contamination": has_pythagoras_contamination,
        "duration_seconds": v_stats["duration_seconds"],
        "file_size_mb": v_stats["file_size_mb"],
        "is_playable": is_playable,
        "output_path": str(out_mp4),
    }

    print(f"  ✓ Subject: {primary_subject} (Is Mathematics: {result['is_mathematics']})")
    print(f"  ✓ Topic: {detected_topic}")
    print(f"  ✓ Equations: {equations[:3]}")
    print(f"  ✓ Expected Answer: {expected_answer}")
    print(f"  ✓ Events: {len(events)} (Pythagoras Contamination: {has_pythagoras_contamination})")
    print(f"  ✓ Video Rendered: {v_stats['duration_seconds']}s, {v_stats['file_size_mb']} MB, Playable: {is_playable}")

    return result


def main():
    cases = [
        ("1_algebra", Path("sample_data/math_audit/1_algebra.png"), Path("sample_data/math_audit/1_algebra.wav")),
        ("2_quadratic", Path("sample_data/math_audit/2_quadratic.png"), Path("sample_data/math_audit/2_quadratic.wav")),
        ("3_geometry_triangle", Path("sample_data/math_audit/3_geometry_triangle.png"), Path("sample_data/math_audit/3_geometry_triangle.wav")),
        ("4_trigonometry", Path("sample_data/math_audit/4_trigonometry.png"), Path("sample_data/math_audit/4_trigonometry.wav")),
        ("5_calculus_diff", Path("sample_data/math_audit/5_calculus_diff.png"), Path("sample_data/math_audit/5_calculus_diff.wav")),
        ("6_calculus_integ", Path("sample_data/math_audit/6_calculus_integ.png"), Path("sample_data/math_audit/6_calculus_integ.wav")),
        ("7_coord_geometry", Path("sample_data/math_audit/7_coord_geometry.png"), Path("sample_data/math_audit/7_coord_geometry.wav")),
        ("pythagoras_benchmark", Path("sample_data/sample_question.png"), Path("sample_data/explanation.wav")),
    ]

    results = []
    for cid, img_p, aud_p in cases:
        res = run_single_category_audit(cid, img_p, aud_p)
        results.append(res)

    out_summary = BASE_DIR / "outputs" / "math_audit_summary.json"
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=======================================================")
    print("AUDIT SUMMARY TABLE")
    print("=======================================================")
    print(f"{'Category':<22} | {'Subject':<12} | {'Formulas':<8} | {'Answer':<12} | {'Pyth Contam':<12} | {'Playable'}")
    print("-" * 80)
    for r in results:
        print(f"{r['case_id']:<22} | {r['primary_subject']:<12} | {r['equations_count']:<8} | {str(r['expected_answer'])[:12]:<12} | {str(r['has_pythagoras_contamination']):<12} | {r['is_playable']}")

    all_passed = all(
        r["is_mathematics"] and not r["has_pythagoras_contamination"] and r["is_playable"]
        for r in results
    )
    print("\nALL AUDIT CATEGORIES FULLY VERIFIED:", all_passed)


if __name__ == "__main__":
    main()
