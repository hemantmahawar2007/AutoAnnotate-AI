#!/usr/bin/env python3
"""
AutoAnnotate AI – Mathematics Edition
Physics Wallah (PW) Screening Assignment: Audio-Synchronized Annotation System for Mathematics

Usage:
    python run_pipeline.py --image <image_path> --audio <audio_path> [--output <output_mp4>] [--fps 24]

Inputs:
    --image : Static background image containing the mathematics question and diagram space.
    --audio : Audio narration file containing the teacher's spoken mathematical explanation.

Outputs:
    Synchronized 24 FPS MP4 video featuring natural teacher pen strokes,
    step-by-step mathematical derivations, diagram callouts, and audio playback.
"""

import sys
import argparse
import time
from pathlib import Path

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.file_handler import get_image_info, get_audio_info, validate_inputs
from modules.transcription import transcribe_audio, save_transcript_json
from modules.subject_classifier import detect_subject
from modules.dynamic_question_understanding import analyze_question_dynamic
from modules.dynamic_annotation_planner import plan_annotations_dynamically
from modules.annotation_schema import save_annotation_plan
from modules.video_generator import generate_annotated_video, get_audio_duration_seconds


# ANSI terminal styling
BOLD = "\033[1m"
GREEN = "\033[92m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
RED = "\033[91m"
RESET = "\033[0m"


def print_banner():
    print(f"""
{CYAN}{BOLD}======================================================================
  AutoAnnotate AI – Mathematics Edition (ONLY FOR MATHEMATICS)
  An Audio-Synchronized Automatic Annotation System for Mathematics
  Physics Wallah (PW) Internship Screening Pipeline
======================================================================{RESET}
""")


def run_automated_annotation(
    image_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path = "outputs/annotated_video.mp4",
    fps: int = 24,
    whisper_model: str = "base",
) -> Path:
    start_time = time.time()
    img_p = Path(image_path).resolve()
    aud_p = Path(audio_path).resolve()
    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    print_banner()

    # Step 1: Validation
    print(f"{BOLD}[Step 1/5] Validating Inputs...{RESET}")
    if not img_p.exists():
        print(f"{RED}Error: Question image not found at {img_p}{RESET}")
        sys.exit(1)
    if not aud_p.exists():
        print(f"{RED}Error: Teacher audio not found at {aud_p}{RESET}")
        sys.exit(1)

    img_info = get_image_info(img_p)
    aud_info = get_audio_info(aud_p)
    print(f"  {GREEN}✓{RESET} Image: {img_p.name} ({img_info.get('width', 1600)}×{img_info.get('height', 900)} px)")
    print(f"  {GREEN}✓{RESET} Audio: {aud_p.name} ({aud_info.get('duration', 0.0):.2f}s, {aud_info.get('sample_rate', 44100)} Hz)")

    # Step 2: Speech-to-Text Transcription with Timestamps
    print(f"\n{BOLD}[Step 2/5] Transcribing Audio with Faster-Whisper ({whisper_model})...{RESET}")
    t_data = transcribe_audio(aud_p, model_size=whisper_model)
    transcript_file = save_transcript_json(
        transcript_data=t_data,
        output_dir=out_p.parent,
        base_name=aud_p.stem,
    )
    segments = t_data.get("segments", [])
    print(f"  {GREEN}✓{RESET} Transcribed {len(segments)} spoken segments across {t_data.get('duration', 0.0):.1f}s")
    for s in segments[:3]:
        print(f"    • [{s.get('start', 0.0):04.1f}s - {s.get('end', 0.0):04.1f}s] \"{s.get('text', '').strip()[:65]}\"")
    if len(segments) > 3:
        print(f"    • ... and {len(segments) - 3} more segments")

    # Step 3: Computer Vision & Subject Layout Analysis
    print(f"\n{BOLD}[Step 3/5] Analyzing Question Image & Spatial Geometry (OpenCV + Tesseract)...{RESET}")
    qu = analyze_question_dynamic(
        transcript_data=t_data,
        image_input=img_p,
    )
    subj_data = qu.get("subject_result") or detect_subject(ocr_text=qu.get("ocr_text", ""), transcript_text=t_data.get("full_text", ""))
    subject_name = subj_data.get("primary_subject", "General Academic")
    print(f"  {GREEN}✓{RESET} Subject Detected: {CYAN}{subject_name}{RESET} (Confidence: {subj_data.get('confidence', 0.9):.1%})")

    if subj_data.get("modal_divergence", False):
        img_s = subj_data.get("image_subject", "Physics")
        aud_s = subj_data.get("audio_subject", "Mathematics")
        print(f"\n{RED}❌ Error: Modal Conflict Detected! Question image is {img_s}, but audio explanation discusses {aud_s}. Video generation blocked.{RESET}")
        sys.exit(1)

    if subject_name != "Mathematics":
        print(f"\n{RED}❌ Error: This application currently supports Mathematics questions only. (Detected: {subject_name}){RESET}")
        sys.exit(1)

    print(f"  {GREEN}✓{RESET} Key Formulas Identified: {qu.get('equations', ['None'])[:3]}")

    # Step 4: Pedagogical Speech-Action Annotation Planning
    print(f"\n{BOLD}[Step 4/5] Constructing Synchronized Whiteboard Annotation Plan...{RESET}")
    canvas_w = img_info.get("width", 1600)
    canvas_h = img_info.get("height", 900)
    plan = plan_annotations_dynamically(
        image_analysis={"subject": subject_name, "ocr_text": qu.get("ocr_text", "")},
        question_understanding=qu,
        transcript_data=t_data,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
    )
    plan_file = out_p.parent / f"{img_p.stem}_plan.json"
    save_annotation_plan(plan, plan_file)
    print(f"  {GREEN}✓{RESET} Generated {len(plan.get('events', []))} synchronized pedagogical events")
    card_rect = plan.get("layout_zones", {}).get("solution_card", [])
    print(f"  {GREEN}✓{RESET} Teacher Solution Card Zone: {card_rect}")

    # Step 5: High-Quality Video Synthesis with FFmpeg
    print(f"\n{BOLD}[Step 5/5] Synthesizing 24 FPS Annotated Video (FFmpeg + Pillow)...{RESET}")

    def on_progress(fraction: float, msg: str):
        pct = int(fraction * 100)
        bar_len = 30
        filled = int(bar_len * fraction)
        bar = "█" * filled + "░" * (bar_len - filled)
        sys.stdout.write(f"\r  [{bar}] {pct}% | {msg[:45]}")
        sys.stdout.flush()

    analysis_file = out_p.parent / "question_analysis.json"
    stats = generate_annotated_video(
        image_path=img_p,
        audio_path=aud_p,
        transcript_path=transcript_file,
        analysis_path=analysis_file if analysis_file.exists() else transcript_file,
        output_mp4_path=out_p,
        fps=fps,
        progress_callback=on_progress,
        annotation_plan=plan,
    )
    print()  # Newline after progress bar

    elapsed = time.time() - start_time
    print(f"""
{GREEN}{BOLD}======================================================================
  🎉 SUCCESS! ANNOTATED VIDEO READY
======================================================================{RESET}
  {BOLD}Output Video:{RESET}    {out_p}
  {BOLD}Resolution:{RESET}      {stats.get('width', canvas_w)} × {stats.get('height', canvas_h)} px
  {BOLD}Framerate:{RESET}       {fps} FPS (H.264 / AAC)
  {BOLD}Duration:{RESET}        {stats.get('duration_seconds', 0.0):.2f} seconds
  {BOLD}Total Frames:{RESET}    {stats.get('total_frames', 0)} frames
  {BOLD}File Size:{RESET}       {stats.get('file_size_mb', 0.0):.2f} MB
  {BOLD}Processing Time:{RESET} {elapsed:.1f} seconds
""")
    return out_p


def main():
    parser = argparse.ArgumentParser(
        description="AutoAnnotate AI — Automated Educational Annotation System (PW Screening Assignment)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--image", "-i",
        required=True,
        help="Path to static question background image (PNG, JPEG, WebP)",
    )
    parser.add_argument(
        "--audio", "-a",
        required=True,
        help="Path to teacher audio narration file (WAV, MP3, M4A, OGG)",
    )
    parser.add_argument(
        "--output", "-o",
        default="outputs/annotated_video.mp4",
        help="Path to output MP4 video file (default: outputs/annotated_video.mp4)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=24,
        help="Video frame rate in frames per second (default: 24)",
    )
    parser.add_argument(
        "--whisper-model",
        default="tiny",
        choices=["tiny", "base", "small", "medium"],
        help="Faster-Whisper model size (default: tiny)",
    )

    args = parser.parse_args()
    run_automated_annotation(
        image_path=args.image,
        audio_path=args.audio,
        output_path=args.output,
        fps=args.fps,
        whisper_model=args.whisper_model,
    )


if __name__ == "__main__":
    main()
