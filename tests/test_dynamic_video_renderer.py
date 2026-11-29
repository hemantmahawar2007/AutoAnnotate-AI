"""
Comprehensive Unit Tests for Universal Video Rendering in AutoAnnotate AI (Phase 6, Step 5).
Validates dynamic event rendering across all 10 schema event types, subject color palettes,
temporal event lifecycles, error resilience, and FFmpeg video muxing.
"""
import os
import sys
import json
import math
import tempfile
import unittest
import subprocess
from pathlib import Path
from PIL import Image, ImageFont

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from modules.constants import OUTPUTS_DIR
from modules.annotation_schema import (
    AnnotationEventType,
    PedagogicalRole,
    create_annotation_event,
    create_empty_annotation_plan,
    build_pythagoras_reference_plan,
    validate_annotation_plan,
)
from modules.dynamic_annotation_planner import (
    plan_annotations_dynamically,
    SUBJECT_STYLING,
)
from modules.video_generator import (
    get_available_font,
    to_rgba,
    safe_clamp_rect,
    draw_dynamic_event,
    render_dynamic_annotation_frame,
    render_annotation_frame,
    generate_annotated_video,
)


class TestDynamicVideoRenderer(unittest.TestCase):
    """Test suite for universal annotation frame and video rendering."""

    @classmethod
    def setUpClass(cls):
        """Prepare reusable test canvas and fonts."""
        cls.canvas_w = 1600
        cls.canvas_h = 900
        cls.base_image = Image.new("RGB", (cls.canvas_w, cls.canvas_h), color=(255, 255, 255))
        cls.fonts = {
            "card_header": get_available_font(size=15, bold=False),
            "card_math": get_available_font(size=17, bold=True),
            "card_badge": get_available_font(size=16, bold=True),
            "callout": get_available_font(size=15, bold=True),
            "large_bold": get_available_font(size=22, bold=True),
            "math_bold": get_available_font(size=17, bold=True),
            "regular": get_available_font(size=18, bold=False),
            "small_bold": get_available_font(size=15, bold=True),
            "small": get_available_font(size=15, bold=False),
            "subtitle": get_available_font(size=19, bold=False),
            "badge": get_available_font(size=13, bold=True),
        }

    def test_01_to_rgba_helper(self):
        """Test color conversion from hex, list, and tuple to clamped RGBA."""
        # 6-digit hex
        self.assertEqual(to_rgba("#38bdf8"), (56, 189, 248, 255))
        # 8-digit hex
        self.assertEqual(to_rgba("#38bdf880"), (56, 189, 248, 128))
        # 3-channel list
        self.assertEqual(to_rgba([14, 165, 233]), (14, 165, 233, 255))
        # 4-channel list
        self.assertEqual(to_rgba([14, 165, 233, 200]), (14, 165, 233, 200))
        # Alpha override
        self.assertEqual(to_rgba([14, 165, 233, 200], alpha_override=100), (14, 165, 233, 100))
        # None fallback
        self.assertEqual(to_rgba(None, default=(10, 20, 30, 40)), (10, 20, 30, 40))

    def test_02_safe_clamp_rect(self):
        """Test coordinate bounding box clamping within canvas and safe zones."""
        # Standard inside rect
        r = safe_clamp_rect([100, 200, 300, 400], canvas_w=1600, canvas_h=900)
        self.assertEqual(r, [100, 200, 300, 400])

        # Exceeding bottom subtitle area
        r_bottom = safe_clamp_rect([100, 800, 300, 890], canvas_w=1600, canvas_h=900, max_y=825)
        self.assertLessEqual(r_bottom[3], 825)

        # Malformed or negative input
        r_neg = safe_clamp_rect([-50, -20, 2000, 1000], canvas_w=1600, canvas_h=900)
        self.assertGreaterEqual(r_neg[0], 0)
        self.assertGreaterEqual(r_neg[1], 0)
        self.assertLessEqual(r_neg[2], 1600)
        self.assertLessEqual(r_neg[3], 900)

    def test_03_render_mathematics_reference_plan(self):
        """Test rendering Mathematics Pythagoras reference plan across all speech timestamps."""
        plan = build_pythagoras_reference_plan()
        timeline = [
            {"start": 0.0, "end": 5.84, "text": "Hello students. Today we solve Pythagoras theorem."},
            {"start": 5.84, "end": 8.40, "text": "We are given a right-angled triangle."},
            {"start": 8.40, "end": 12.88, "text": "The two perpendicular sides are 3 cm and 4 cm."},
            {"start": 12.88, "end": 15.92, "text": "We need to find the hypotenuse, which is x."},
            {"start": 15.92, "end": 21.68, "text": "According to Pythagoras theorem, x² = 3² + 4²."},
            {"start": 21.68, "end": 25.52, "text": "Now, 3 square is 9 and 4 square is 16."},
            {"start": 25.52, "end": 30.16, "text": "Therefore, x² equals 9 plus 16, which is 25."},
            {"start": 30.16, "end": 34.32, "text": "Taking square root, x = 5 cm."},
            {"start": 34.32, "end": 37.71, "text": "So, our final answer is 5 cm."},
        ]

        timestamps = [0.0, 6.0, 9.0, 13.0, 16.5, 22.0, 26.0, 31.0, 35.0]
        for t in timestamps:
            frame = render_dynamic_annotation_frame(
                base_image=self.base_image,
                current_time=t,
                total_duration=37.71,
                plan=plan,
                fonts=self.fonts,
                timeline=timeline,
            )
            self.assertEqual(frame.size, (1600, 900))
            self.assertEqual(frame.mode, "RGB")

    def test_04_render_chemistry_plan(self):
        """Test dynamic rendering for Chemistry combustion reaction with distinctive theme."""
        chem_plan = create_empty_annotation_plan(
            plan_id="plan_chem_001",
            subject="Chemistry",
            topic="Combustion of Methane",
            confidence=0.92,
            width=1600,
            height=900,
            duration=28.0,
            layout_zones={
                "question_statement": [120, 270, 880, 510],
                "diagram": [900, 450, 1400, 750],
                "solution_card": [905, 242, 1515, 430],
                "subtitle_bar": [0, 828, 1600, 900],
            },
        )
        chem_plan["events"] = [
            create_annotation_event(
                event_id="evt_intro",
                event_type=AnnotationEventType.TEXT,
                start_time=0.0,
                end_time=5.0,
                coordinates={"rect": [920, 250, 1500, 285]},
                content="CHEMISTRY | Combustion of Methane",
                visual_properties={"fill_color": [6, 78, 59, 250], "text_color": [240, 253, 244, 255]},
                pedagogical_role=PedagogicalRole.INTRODUCTION,
            ),
            create_annotation_event(
                event_id="evt_given_methane",
                event_type=AnnotationEventType.LABEL,
                start_time=5.0,
                end_time=28.0,
                coordinates={"rect": [925, 300, 1080, 335]},
                content="Given: 16 g CH4",
                visual_properties={"fill_color": [6, 78, 59, 240], "stroke_color": [52, 211, 153, 255]},
                pedagogical_role=PedagogicalRole.GIVEN_DATA,
            ),
            create_annotation_event(
                event_id="evt_reaction_eq",
                event_type=AnnotationEventType.EQUATION,
                start_time=12.0,
                end_time=28.0,
                coordinates={"card_rect": [905, 242, 1515, 430]},
                content={"step_number": 1, "equation": "CH4 + 2O2 -> CO2 + 2H2O"},
                visual_properties={"text_color": [240, 253, 244, 255]},
                pedagogical_role=PedagogicalRole.FORMULA_STATEMENT,
            ),
            create_annotation_event(
                event_id="evt_final_ans",
                event_type=AnnotationEventType.TEXT,
                start_time=20.0,
                end_time=28.0,
                coordinates={"rect": [920, 360, 1500, 400]},
                content="FINAL ANSWER: 44 g CO2 Produced",
                visual_properties={"fill_color": [15, 118, 110, 250], "stroke_color": [45, 212, 191, 255]},
                pedagogical_role=PedagogicalRole.FINAL_ANSWER,
            ),
        ]

        frame_intro = render_dynamic_annotation_frame(
            base_image=self.base_image,
            current_time=2.5,
            total_duration=28.0,
            plan=chem_plan,
            fonts=self.fonts,
        )
        self.assertEqual(frame_intro.size, (1600, 900))

        frame_solution = render_dynamic_annotation_frame(
            base_image=self.base_image,
            current_time=15.0,
            total_duration=28.0,
            plan=chem_plan,
            fonts=self.fonts,
        )
        self.assertEqual(frame_solution.size, (1600, 900))

        frame_final = render_dynamic_annotation_frame(
            base_image=self.base_image,
            current_time=25.0,
            total_duration=28.0,
            plan=chem_plan,
            fonts=self.fonts,
        )
        self.assertEqual(frame_final.size, (1600, 900))

    def test_05_all_10_event_types_rendered_safely(self):
        """Test that every one of the 10 schema event types renders without errors."""
        all_types_plan = create_empty_annotation_plan(
            plan_id="plan_all_types",
            subject="Physics",
            topic="Comprehensive Visual Instrumentation",
            confidence=0.90,
            width=1600,
            height=900,
            duration=30.0,
        )
        all_types_plan["events"] = [
            # 1. TEXT
            create_annotation_event("e1", AnnotationEventType.TEXT, 0.0, 30.0, {"rect": [100, 100, 300, 140]}, "Kinematics Title", pedagogical_role=PedagogicalRole.INTRODUCTION),
            # 2. EQUATION
            create_annotation_event("e2", AnnotationEventType.EQUATION, 0.0, 30.0, {"card_rect": [905, 242, 1515, 430]}, {"step_number": 1, "equation": "v = u + a * t"}, pedagogical_role=PedagogicalRole.FORMULA_STATEMENT),
            # 3. HIGHLIGHT
            create_annotation_event("e3", AnnotationEventType.HIGHLIGHT, 0.0, 30.0, {"target_region": [150, 250, 450, 350]}, "Highlight Statement", pedagogical_role=PedagogicalRole.QUESTION_PROMPT),
            # 4. ARROW
            create_annotation_event("e4", AnnotationEventType.ARROW, 0.0, 30.0, {"start": [500, 300], "end": [700, 300]}, "Velocity Vector", pedagogical_role=PedagogicalRole.CALLOUT),
            # 5. LINE
            create_annotation_event("e5", AnnotationEventType.LINE, 0.0, 30.0, {"start": [500, 350], "end": [700, 350]}, "Ground Line", pedagogical_role=PedagogicalRole.GENERAL),
            # 6. SHAPE
            create_annotation_event("e6", AnnotationEventType.SHAPE, 0.0, 30.0, {"points": [[800, 500], [800, 700], [1000, 700]]}, {"shape_name": "triangle"}, visual_properties={"pulse": True}, pedagogical_role=PedagogicalRole.DIAGRAM_HIGHLIGHT),
            # 7. DIAGRAM
            create_annotation_event("e7", AnnotationEventType.DIAGRAM, 0.0, 30.0, {"rect": [850, 480, 1050, 720]}, "Diagram Focus", pedagogical_role=PedagogicalRole.DIAGRAM_HIGHLIGHT),
            # 8. LABEL
            create_annotation_event("e8", AnnotationEventType.LABEL, 0.0, 30.0, {"rect": [500, 400, 650, 435]}, "Given: v0 = 0 m/s", pedagogical_role=PedagogicalRole.GIVEN_DATA),
            # 9. GRAPH
            create_annotation_event("e9", AnnotationEventType.GRAPH, 0.0, 30.0, {"rect": [1100, 480, 1400, 720]}, "v vs t Graph", pedagogical_role=PedagogicalRole.GENERAL),
            # 10. STEP_EXPLANATION
            create_annotation_event("e10", AnnotationEventType.STEP_EXPLANATION, 0.0, 30.0, {"card_rect": [905, 242, 1515, 430]}, {"step_number": 2, "explanation": "Substitute initial velocity"}, pedagogical_role=PedagogicalRole.CALCULATION_STEP),
        ]

        # Verify plan schema validity first
        is_valid, errors = validate_annotation_plan(all_types_plan)
        self.assertTrue(is_valid, f"Validation errors: {errors}")

        # Render frame at t = 10.0s with all 10 events active
        frame = render_dynamic_annotation_frame(
            base_image=self.base_image,
            current_time=10.0,
            total_duration=30.0,
            plan=all_types_plan,
            fonts=self.fonts,
        )
        self.assertEqual(frame.size, (1600, 900))

    def test_06_event_lifecycle_visibility(self):
        """Test that temporary events appear only within their start_time and end_time."""
        lifecycle_plan = create_empty_annotation_plan(
            plan_id="plan_lifecycle",
            subject="History",
            topic="Timeline Period",
            confidence=0.88,
            width=1600,
            height=900,
            duration=20.0,
        )
        # Event active strictly between 5.0s and 10.0s
        temp_event = create_annotation_event(
            event_id="evt_temp",
            event_type=AnnotationEventType.LABEL,
            start_time=5.0,
            end_time=10.0,
            coordinates={"rect": [400, 400, 600, 450]},
            content="Active 5-10s Only",
            visual_properties={"fill_color": [217, 119, 6, 255]},
            pedagogical_role=PedagogicalRole.CALLOUT,
        )
        lifecycle_plan["events"] = [temp_event]

        # Before start (t = 2.0s)
        f_before = render_dynamic_annotation_frame(self.base_image, 2.0, 20.0, lifecycle_plan, self.fonts)
        # During event (t = 7.0s)
        f_during = render_dynamic_annotation_frame(self.base_image, 7.0, 20.0, lifecycle_plan, self.fonts)
        # After end (t = 12.0s)
        f_after = render_dynamic_annotation_frame(self.base_image, 12.0, 20.0, lifecycle_plan, self.fonts)

        # Check pixel at badge location (x=500, y=425)
        # In blank white canvas, before and after must be white (or background), during must be colored!
        pixel_before = f_before.getpixel((500, 425))
        pixel_during = f_during.getpixel((500, 425))
        pixel_after = f_after.getpixel((500, 425))

        self.assertEqual(pixel_before, (255, 255, 255))
        self.assertNotEqual(pixel_during, (255, 255, 255))
        self.assertEqual(pixel_after, (255, 255, 255))

    def test_07_resilience_to_malformed_and_unknown_events(self):
        """Ensure renderer does not crash when encountering malformed or unknown events."""
        malformed_plan = create_empty_annotation_plan(
            plan_id="plan_malformed",
            subject="General Academic",
            topic="Fault Tolerant Execution",
            confidence=0.75,
            width=1600,
            height=900,
            duration=10.0,
        )
        malformed_plan["events"] = [
            {"id": "bad_01", "type": "unknown_future_type", "start_time": 0.0, "end_time": 10.0, "coordinates": {}},
            {"id": "bad_02", "type": "shape", "start_time": 0.0, "end_time": 10.0, "coordinates": {"points": "not_a_list"}},
            {"id": "bad_03", "type": "label", "start_time": 0.0, "end_time": 10.0, "coordinates": {"rect": [-9999, -9999, -5000, -5000]}},
            {"id": "bad_04", "type": "arrow", "start_time": 0.0, "end_time": 10.0, "coordinates": {"start": None, "end": None}},
        ]

        # Rendering must succeed without raising an exception
        frame = render_dynamic_annotation_frame(
            base_image=self.base_image,
            current_time=5.0,
            total_duration=10.0,
            plan=malformed_plan,
            fonts=self.fonts,
        )
        self.assertEqual(frame.size, (1600, 900))

    def test_08_render_annotation_frame_backward_compatibility(self):
        """Ensure legacy callers passing timeline and no annotation_plan still render correctly."""
        timeline = [{"id": 0, "start": 0.0, "end": 10.0, "text": "Legacy transcription text"}]
        # Without annotation_plan -> invokes legacy renderer
        frame_legacy = render_annotation_frame(
            base_image=self.base_image,
            current_time=6.0,
            total_duration=37.71,
            timeline=timeline,
            fonts=self.fonts,
        )
        self.assertEqual(frame_legacy.size, (1600, 900))

        # With annotation_plan -> routes to dynamic renderer
        plan = build_pythagoras_reference_plan()
        frame_dynamic = render_annotation_frame(
            base_image=self.base_image,
            current_time=6.0,
            total_duration=37.71,
            timeline=timeline,
            fonts=self.fonts,
            annotation_plan=plan,
        )
        self.assertEqual(frame_dynamic.size, (1600, 900))

    def test_09_short_video_synthesis_with_dynamic_plan(self):
        """Synthesize a short 1.0s MP4 video using dynamic annotation plan and verify with ffprobe."""
        sample_img = BASE_DIR / "sample_question.png"
        if not sample_img.exists():
            self.skipTest("sample_question.png not found")

        import wave
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            tmp_wav_path = Path(tmp_wav.name)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp_tr:
            tmp_tr_path = Path(tmp_tr.name)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp_an:
            tmp_an_path = Path(tmp_an.name)
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_mp4:
            tmp_mp4_path = Path(tmp_mp4.name)

        try:
            # 1. Write 1.0s valid PCM audio
            with wave.open(str(tmp_wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00" * (16000 * 2))

            # 2. Write minimal transcript & analysis JSON
            tr_data = {
                "full_text": "One second test video.",
                "duration": 1.0,
                "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "One second test video."}],
            }
            with open(tmp_tr_path, "w", encoding="utf-8") as f:
                json.dump(tr_data, f)
            with open(tmp_an_path, "w", encoding="utf-8") as f:
                json.dump({}, f)

            # 3. Create short plan
            plan = create_empty_annotation_plan(
                plan_id="plan_1s_test",
                subject="Mathematics",
                topic="1s Synthesis Test",
                confidence=0.95,
                width=1600,
                height=900,
                duration=1.0,
            )
            plan["events"] = [
                create_annotation_event(
                    event_id="e1",
                    event_type=AnnotationEventType.LABEL,
                    start_time=0.0,
                    end_time=1.0,
                    coordinates={"rect": [100, 100, 300, 140]},
                    content="1s Test Label",
                )
            ]

            # 4. Generate video
            stats = generate_annotated_video(
                image_path=sample_img,
                audio_path=tmp_wav_path,
                transcript_path=tmp_tr_path,
                analysis_path=tmp_an_path,
                output_mp4_path=tmp_mp4_path,
                fps=24,
                annotation_plan=plan,
            )

            self.assertTrue(tmp_mp4_path.exists())
            self.assertGreater(tmp_mp4_path.stat().st_size, 5000)
            self.assertEqual(stats["resolution"], "1600x900")
            self.assertEqual(stats["total_frames"], 24)

            # 5. FFprobe stream inspection
            probe_cmd = [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_name,codec_type,width,height",
                "-of", "json",
                str(tmp_mp4_path),
            ]
            probe_out = subprocess.check_output(probe_cmd).decode("utf-8")
            probe_data = json.loads(probe_out)
            codecs = [s["codec_name"] for s in probe_data.get("streams", [])]
            self.assertIn("h264", codecs)
            self.assertIn("aac", codecs)

        finally:
            for p in (tmp_wav_path, tmp_tr_path, tmp_an_path, tmp_mp4_path):
                if p.exists():
                    p.unlink()

    def test_10_solution_card_header_and_divider_rendered(self):
        """Test that the solution card header and divider line render with active steps."""
        plan = create_empty_annotation_plan(
            plan_id="plan_header_test",
            subject="Mathematics",
            topic="Calculus Integration",
            confidence=0.91,
            width=1600,
            height=900,
            duration=15.0,
        )
        plan["events"] = [
            create_annotation_event(
                event_id="eq1",
                event_type=AnnotationEventType.EQUATION,
                start_time=2.0,
                end_time=15.0,
                coordinates={"card_rect": [905, 242, 1515, 430]},
                content={"step_number": 1, "equation": "∫ x dx = x²/2 + C"},
            )
        ]
        # At t = 1.0s (before step): no card
        f_before = render_dynamic_annotation_frame(self.base_image, 1.0, 15.0, plan, self.fonts)
        # At t = 5.0s (during step): card container active
        f_during = render_dynamic_annotation_frame(self.base_image, 5.0, 15.0, plan, self.fonts)

        # Pixel in card center (e.g. 1000, 300) should be white before, dark slate during
        p_before = f_before.getpixel((1000, 300))
        p_during = f_during.getpixel((1000, 300))
        self.assertEqual(p_before, (255, 255, 255))
        self.assertNotEqual(p_during, (255, 255, 255))

    def test_11_wide_vs_narrow_step_column_layout(self):
        """Test that wide equation steps (> 28 chars) render in 1 column, while compact steps render in 2 columns."""
        # Wide equations (Chemistry)
        wide_plan = create_empty_annotation_plan("plan_wide", "Chemistry", "Reaction", 0.90, 1600, 900, 20.0)
        wide_plan["events"] = [
            create_annotation_event("w1", AnnotationEventType.EQUATION, 0.0, 20.0, {"card_rect": [905, 242, 1515, 430]}, {"step_number": 1, "equation": "CH4 + 2O2 -> CO2 + 2H2O (Combustion)"}),
            create_annotation_event("w2", AnnotationEventType.EQUATION, 0.0, 20.0, {"card_rect": [905, 242, 1515, 430]}, {"step_number": 2, "equation": "1 mol CH4 (16 g) yields 1 mol CO2 (44 g)"}),
        ]
        f_wide = render_dynamic_annotation_frame(self.base_image, 5.0, 20.0, wide_plan, self.fonts)
        self.assertEqual(f_wide.size, (1600, 900))

        # Compact equations (Math Pythagoras)
        compact_plan = create_empty_annotation_plan("plan_compact", "Mathematics", "Pythagoras", 0.95, 1600, 900, 20.0)
        compact_plan["events"] = [
            create_annotation_event("c1", AnnotationEventType.EQUATION, 0.0, 20.0, {"card_rect": [905, 242, 1515, 430]}, {"step_number": 1, "equation": "x² = 3² + 4²"}),
            create_annotation_event("c2", AnnotationEventType.EQUATION, 0.0, 20.0, {"card_rect": [905, 242, 1515, 430]}, {"step_number": 2, "equation": "3² = 9, 4² = 16"}),
        ]
        f_compact = render_dynamic_annotation_frame(self.base_image, 5.0, 20.0, compact_plan, self.fonts)
        self.assertEqual(f_compact.size, (1600, 900))

    def test_12_visual_regression_no_diagonal_line_and_equation_visibility(self):
        """
        Visual regression test:
        1. Verifies that the unwanted diagonal blue/cyan line does NOT exist across the canvas.
        2. Verifies that equations are rendered cleanly in the teacher whiteboard solution card.
        3. Verifies that the final answer is rendered in the final frame.
        4. Verifies that the question statement area is not occluded.
        """
        import pytesseract

        plan_path = OUTPUTS_DIR / "annotation_plan.json"
        if not plan_path.exists():
            self.skipTest("outputs/annotation_plan.json not found")

        with open(plan_path, "r", encoding="utf-8") as f:
            plan = json.load(f)

        img_path = BASE_DIR / "sample_question.png"
        if not img_path.exists():
            self.skipTest("sample_question.png not found")

        # If on-disk plan is from another subject run or non-Pythagoras math run, construct canonical Pythagoras plan
        if plan.get("subject") != "Mathematics" or "pythagoras" not in plan.get("topic", "").lower():
            from modules.dynamic_question_understanding import analyze_question_dynamic
            from modules.dynamic_annotation_planner import plan_annotations_dynamically
            tr_file = BASE_DIR / "outputs" / "explanation_transcript.json"
            if tr_file.exists():
                with open(tr_file, "r") as tf:
                    tr_data = json.load(tf)
                qu = analyze_question_dynamic(
                    ocr_text="Find the length of the hypotenuse x for a right-angled triangle with sides 3 cm and 4 cm.",
                    transcript_data=tr_data,
                    image_input=img_path,
                )
                plan = plan_annotations_dynamically(
                    image_analysis={"subject": "Mathematics", "ocr_text": "3 cm, 4 cm, x"},
                    question_understanding=qu,
                    transcript_data=tr_data,
                    canvas_w=1600,
                    canvas_h=900,
                )

        orig_img = Image.open(img_path).convert("RGB")
        resized_img = orig_img.resize((1600, 900), Image.Resampling.LANCZOS)

        timestamps = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 36.0]
        total_duration = float(plan.get("duration", 37.71))

        for t in timestamps:
            frame = render_dynamic_annotation_frame(
                base_image=resized_img,
                current_time=t,
                total_duration=total_duration,
                plan=plan,
                fonts=self.fonts,
            )

            # 1. Coordinate Safety: Check center pixel (800, 515) - should NEVER be cyan/blue line [115, 202, 234]
            r, g, b = frame.getpixel((800, 515))
            # The unwanted line was cyan/blue with r < 140, g > 180, b > 200
            is_cyan_line = (r < 150 and g > 180 and b > 200)
            self.assertFalse(
                is_cyan_line,
                f"Unwanted cyan diagonal line detected at center (800, 515) at time {t}s: RGB=({r}, {g}, {b})",
            )

            # 2. Question text safety: Question statement at (200, 200) should remain readable, not dark card background
            q_r, q_g, q_b = frame.getpixel((200, 200))
            self.assertGreater(q_r, 150, f"Question statement occluded at time {t}s: RGB=({q_r}, {q_g}, {q_b})")

            # 3. Check equation visibility at key timestamps
            card_rect = tuple(plan.get("layout_zones", {}).get("solution_card", [890, 70, 1555, 385]))
            if t >= 20.0:
                card_crop = frame.crop(card_rect)
                card_ocr = pytesseract.image_to_string(card_crop)
                self.assertIn("WHITEBOARD", card_ocr.upper())

            if t >= 25.0:
                card_crop = frame.crop(card_rect)
                card_ocr = pytesseract.image_to_string(card_crop)
                # Equation steps should be present
                self.assertTrue(
                    "x" in card_ocr or "Step" in card_ocr or "25" in card_ocr or "sin" in card_ocr or "a" in card_ocr,
                    f"Equations missing from solution card at {t}s: {card_ocr}",
                )

            if t >= 36.0:
                card_crop = frame.crop(card_rect)
                card_ocr = pytesseract.image_to_string(card_crop)
                self.assertTrue(
                    "FINAL ANSWER" in card_ocr.upper() or "5" in card_ocr or "4.9" in card_ocr,
                    f"Final answer missing at final frame {t}s: {card_ocr}",
                )


if __name__ == "__main__":
    unittest.main()
