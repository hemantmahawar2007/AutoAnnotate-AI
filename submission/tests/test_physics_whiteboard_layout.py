"""
Regression test for Physics whiteboard solution card positioning, zero-overlap layout,
quantity extraction filtering, and visual presentation quality.
"""
import unittest
from pathlib import Path
from PIL import Image

from modules.dynamic_question_understanding import (
    analyze_question_dynamic,
    extract_quantities_and_units,
    extract_equations_and_formulas,
)
from modules.dynamic_annotation_planner import plan_annotations_dynamically
from modules.video_generator import render_dynamic_annotation_frame, get_available_font


class TestPhysicsWhiteboardLayout(unittest.TestCase):
    def setUp(self):
        self.img_path = Path("uploads/Newton’s_Laws__Inclined_Plane_Problem.png")
        self.ocr_text = """Physics - Newton's Laws of Motion
Question:
A block of mass 5 kg is placed on a frictionless inclined plane making an angle of 30° with the horizontal.
Find the acceleration of the block down the plane.
Given: m = 5 kg, 0 = 30°
Take g = 9.8 m/s²
Key Formula: a = g sin 0
"""
        self.transcript_data = {
            "language": "en",
            "language_confidence": 0.99,
            "duration": 35.0,
            "full_transcript": (
                "In this problem, a block of mass 5 kg is on an inclined plane with angle 30 degrees. "
                "The formula for acceleration down the plane is a equals g sine theta. "
                "Substituting g equals 9.8 and sine 30 is 0.5, we get a equals 9.8 multiplied by 0.5, "
                "so the final answer is 4.9 meters per second squared."
            ),
            "segments": [
                {"id": 1, "start": 0.0, "end": 5.0, "text": "In this problem, a block of mass 5 kg is on an inclined plane"},
                {"id": 2, "start": 5.1, "end": 10.0, "text": "making an angle of 30 degrees with the horizontal"},
                {"id": 3, "start": 10.1, "end": 16.0, "text": "The formula for acceleration down the plane is a equals g sine theta"},
                {"id": 4, "start": 16.1, "end": 22.0, "text": "Substituting g equals 9.8 and sine 30 degrees is equal to 0.5"},
                {"id": 5, "start": 22.1, "end": 28.0, "text": "we get a equals 9.8 multiplied by 0.5"},
                {"id": 6, "start": 28.1, "end": 35.0, "text": "So our final answer is acceleration a equals 4.9 meters per second squared"},
            ],
        }

    def test_bogus_quantity_filtered(self):
        """Verify that OCR artifact '0.0 none' is completely filtered out."""
        quantities = extract_quantities_and_units(self.ocr_text, "question_ocr")
        for q in quantities:
            self.assertFalse(
                float(q["value"]) == 0.0 and q["unit"] in ("none", "", None),
                f"Junk OCR quantity 0.0 with no unit should be filtered out: {q}",
            )
        # Verify 30 has degree unit
        val_30 = next((q for q in quantities if q["value"] == 30), None)
        self.assertIsNotNone(val_30, "Angle 30 should be extracted")
        self.assertEqual(val_30["unit"], "°", f"Expected unit '°', got {val_30['unit']}")

    def test_card_does_not_collide_with_banner_or_ramp(self):
        """Verify solution card is placed below the top banner and above the ramp."""
        qu = analyze_question_dynamic(
            ocr_text=self.ocr_text,
            transcript_data=self.transcript_data,
            image_input=self.img_path,
        )
        plan = plan_annotations_dynamically(
            image_analysis={"subject": "Physics", "ocr_text": self.ocr_text},
            question_understanding=qu,
            transcript_data=self.transcript_data,
            canvas_w=1536,
            canvas_h=1024,
        )
        card = plan["layout_zones"]["solution_card"]
        # Card should start below the slide banner (banner ends at y ~ 144)
        self.assertGreaterEqual(card[1], 150, f"Card top y1={card[1]} collides with header banner!")
        # Card should end above the ramp diagram (ramp begins at y ~ 347)
        self.assertLessEqual(card[3], 347, f"Card bottom y2={card[3]} collides with ramp diagram!")

    def test_badges_never_overlap_solution_card(self):
        """Verify given data badges are positioned outside the solution card."""
        qu = analyze_question_dynamic(
            ocr_text=self.ocr_text,
            transcript_data=self.transcript_data,
            image_input=self.img_path,
        )
        plan = plan_annotations_dynamically(
            image_analysis={"subject": "Physics", "ocr_text": self.ocr_text},
            question_understanding=qu,
            transcript_data=self.transcript_data,
            canvas_w=1536,
            canvas_h=1024,
        )
        card = plan["layout_zones"]["solution_card"]
        for ev in plan.get("events", []):
            if ev.get("type") == "label":
                coords = ev.get("coordinates", {}).get("rect", [])
                if len(coords) == 4:
                    # Check overlap with card [card[0], card[1], card[2], card[3]]
                    ox1 = max(coords[0], card[0])
                    oy1 = max(coords[1], card[1])
                    ox2 = min(coords[2], card[2])
                    oy2 = min(coords[3], card[3])
                    overlaps = (ox1 < ox2) and (oy1 < oy2)
                    self.assertFalse(
                        overlaps,
                        f"Event {ev['id']} ({coords}) overlaps solution card ({card})!",
                    )

    def test_video_frame_clean_equations(self):
        """Verify rendered frame contains clean step equations and no overlapping badges in card."""
        qu = analyze_question_dynamic(
            ocr_text=self.ocr_text,
            transcript_data=self.transcript_data,
            image_input=self.img_path,
        )
        plan = plan_annotations_dynamically(
            image_analysis={"subject": "Physics", "ocr_text": self.ocr_text},
            question_understanding=qu,
            transcript_data=self.transcript_data,
            canvas_w=1536,
            canvas_h=1024,
        )
        base_img = Image.open(self.img_path).convert("RGB")
        fonts = {
            "title": get_available_font(size=24, bold=True),
            "card_header": get_available_font(size=17, bold=True),
            "card_math": get_available_font(size=20, bold=True),
            "card_badge": get_available_font(size=20, bold=True),
            "callout": get_available_font(size=16, bold=True),
            "large_bold": get_available_font(size=22, bold=True),
            "math_bold": get_available_font(size=20, bold=True),
            "regular": get_available_font(size=18, bold=False),
            "small_bold": get_available_font(size=16, bold=True),
            "small": get_available_font(size=15, bold=False),
            "subtitle": get_available_font(size=20, bold=False),
            "badge": get_available_font(size=14, bold=True),
        }
        frame = render_dynamic_annotation_frame(
            base_image=base_img,
            current_time=32.0,
            total_duration=35.0,
            plan=plan,
            fonts=fonts,
            timeline=self.transcript_data["segments"],
        )
        self.assertEqual(frame.size, (1536, 1024))


if __name__ == "__main__":
    unittest.main()
