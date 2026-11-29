"""
Test suite for safe subject-agnostic UI rendering in Phase 3 and Phase 6.
Guarantees zero-crash resilience against empty/missing lists, non-geometric subjects (Physics/Chemistry),
and protects against false verified solution cards.
"""
import unittest
from unittest.mock import MagicMock, patch
from modules.ui_components import render_phase3_analysis_section, render_phase6_universal_section
from modules.dynamic_question_understanding import analyze_question_dynamic
from modules.dynamic_annotation_planner import plan_annotations_dynamically
from modules.annotation_schema import validate_annotation_plan
from modules.subject_classifier import detect_subject


class TestSafeUIRendering(unittest.TestCase):
    """Test suite covering safe UI rendering across Mathematics, Physics, and Non-Educational documents."""

    def setUp(self):
        self.mock_st_patcher = patch("modules.ui_components.st")
        self.mock_st = self.mock_st_patcher.start()
        # Mock columns and tabs contexts
        self.mock_st.columns.side_effect = lambda n: [MagicMock() for _ in range(n if isinstance(n, int) else len(n))]
        self.mock_st.tabs.side_effect = lambda titles: [MagicMock() for _ in titles]

    def tearDown(self):
        self.mock_st_patcher.stop()

    def _collect_markdown_text(self) -> str:
        all_chunks = []
        for call in self.mock_st.markdown.call_args_list:
            all_chunks.append(str(call[0][0]))
        for tab in self.mock_st.tabs.return_value:
            for call in tab.markdown.call_args_list:
                all_chunks.append(str(call[0][0]))
        return " ".join(all_chunks)

    def test_01_empty_perpendicular_sides_does_not_crash(self):
        """Regression Test 1: Empty list for perpendicular_sides must not crash with IndexError."""
        data = {
            "extracted_question_text": "Physics inclined plane acceleration calculation.",
            "detected_diagram": {"shape": "None", "confidence": 0.0},
            "detected_labels": {"perpendicular_sides": [], "hypotenuse": ""},
            "numerical_values": {"image_detected": [], "transcript_derived": [], "mathematically_calculated": []},
            "image_transcript_consistency": {"score": 0.8, "matched_elements": []},
            "exact_solution": {"has_solution": False},
            "is_educational": True,
            "subject": "Physics",
        }
        # Must execute cleanly without IndexError
        render_phase3_analysis_section(data)
        out = self._collect_markdown_text()
        self.assertNotIn("3 cm", out)
        self.assertNotIn("4 cm", out)

    def test_02_missing_perpendicular_sides_does_not_crash(self):
        """Regression Test 2: Missing perpendicular_sides key must not crash."""
        data = {
            "extracted_question_text": "Calculate force F = ma.",
            "detected_diagram": {},
            "detected_labels": {},
            "numerical_values": {},
            "image_transcript_consistency": {},
            "exact_solution": {},
            "is_educational": True,
            "subject": "Physics",
        }
        render_phase3_analysis_section(data)

    def test_03_physics_question_processed_correctly(self):
        """Regression Test 3: Physics question with mass, angle, gravity is processed cleanly."""
        ocr = "A block of mass 5 kg is placed on a frictionless inclined plane making an angle of 30° with the horizontal. Find the acceleration of the block down the plane. Take g = 9.8 m/s²."
        subj = detect_subject(ocr_text=ocr)
        self.assertEqual(subj["primary_subject"], "Physics")

        under = analyze_question_dynamic(ocr_text=ocr)
        self.assertEqual(under["detected_subject"]["primary_subject"], "Physics")
        self.assertIn("Inclined Plane", under["detected_topic"])

        # Check given quantities
        vals = [g["value"] for g in under["given_information"]]
        self.assertIn(5.0, vals)
        self.assertIn(30.0, vals)

        # Check equation and answer
        self.assertIn("a = g · sin(θ)", under["equations"])
        self.assertIn("a = 4.9 m/s²", under["equations"])
        self.assertEqual(under["expected_answer"], "a = 4.9 m/s²")

    def test_04_physics_question_no_pythagoras_labels_or_formulas(self):
        """Regression Test 4: Physics question must never receive Pythagoras labels, formulas, or hypotenuse tags."""
        ocr = "A block of mass 5 kg is placed on a frictionless inclined plane making an angle of 30° with the horizontal. Find the acceleration of the block down the plane. Take g = 9.8 m/s²."
        under = analyze_question_dynamic(ocr_text=ocr)
        plan = plan_annotations_dynamically(under)

        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"Plan validation errors: {errors}")

        for evt in plan["events"]:
            c_str = str(evt.get("content", ""))
            self.assertNotIn("Hypotenuse", c_str)
            self.assertNotIn("Pythagoras", c_str)
            self.assertNotIn("a² + b² = c²", c_str)
            self.assertNotIn("x² = 3² + 4²", c_str)

        final_evt = [e for e in plan["events"] if e["pedagogical_role"] == "final_answer"][0]
        self.assertIn("4.9", str(final_evt["content"]))
        self.assertIn("a =", str(final_evt["content"]))

    def test_05_empty_ocr_output_does_not_crash(self):
        """Regression Test 5: Empty OCR text string must be handled gracefully without crashing."""
        under = analyze_question_dynamic(ocr_text="", transcript_data="")
        self.assertIsInstance(under, dict)
        plan = plan_annotations_dynamically(under)
        self.assertIsInstance(plan, dict)

    def test_06_missing_equations_does_not_crash(self):
        """Regression Test 6: Missing equations must not crash planner or UI."""
        under = {
            "detected_subject": {"primary_subject": "General Academic", "confidence": 0.6},
            "detected_topic": "General Academic Discussion",
            "question_statement": "Discuss the causes of the French Revolution.",
            "instructions": [],
            "interrogative_directive": "discuss",
            "given_information": [],
            "asked_information": [],
            "equations": [],
            "image_regions": {},
        }
        plan = plan_annotations_dynamically(under)
        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"Plan validation failed: {errors}")

    def test_07_pythagoras_sample_still_works(self):
        """Regression Test 7: Standard Pythagoras mathematics sample continues to function with verified solution."""
        pyth_analysis = {
            "extracted_question_text": "In the right-angled triangle shown below, sides are 3 cm and 4 cm. Find hypotenuse x.",
            "detected_diagram": {"shape": "Right-angled triangle", "confidence": 0.95, "pixel_ratio_approximation": "0.75 : 1.0 : 1.25"},
            "detected_labels": {"perpendicular_sides": ["3 cm", "4 cm"], "hypotenuse": "x cm", "right_angle_marker_detected": True},
            "numerical_values": {
                "image_detected": [{"value": 3.0, "unit": "cm"}, {"value": 4.0, "unit": "cm"}],
                "transcript_derived": [{"value": 5.0, "unit": "cm"}],
                "mathematically_calculated": [{"target": "Hypotenuse (x)", "formula": "x² = 3² + 4²", "value": "5.0", "unit": "cm", "matches_transcript_answer": True}]
            },
            "image_transcript_consistency": {"score": 0.96, "matched_elements": ["Side A: 3 cm", "Side B: 4 cm"], "mathematical_verification": "Mathematically verified."},
            "exact_solution": {
                "has_solution": True,
                "theorem": "Pythagoras Theorem",
                "target_variable": "Hypotenuse (x)",
                "formula": "x² = a² + b²",
                "step_by_step_derivation": ["x² = 3² + 4²", "x² = 9 + 16", "x² = 25", "x = 5 cm"],
                "final_exact_answer": "x = 5 cm",
                "verification_status": "100% Mathematically Verified"
            },
            "is_educational": True,
            "expected_answer": "x = 5 cm",
            "subject": "Mathematics",
        }
        render_phase3_analysis_section(pyth_analysis)
        out = self._collect_markdown_text()
        self.assertIn("Pythagoras Theorem", out)
        self.assertIn("3 cm", out)
        self.assertIn("4 cm", out)
        self.assertIn("x = 5 cm", out)

    def test_08_receipt_non_educational_document_protection(self):
        """Regression Test 8: Non-educational document does not display solution card or math derivation."""
        receipt_data = {
            "extracted_question_text": "Tax Invoice Invoice No 12345 Customer Total 450.00",
            "detected_diagram": {"shape": "None", "confidence": 0.0},
            "detected_labels": {"perpendicular_sides": [], "hypotenuse": ""},
            "is_educational": False,
            "document_type": "commercial_receipt_or_invoice",
            "subject": "Non-Educational Document",
        }
        render_phase3_analysis_section(receipt_data)
        out = self._collect_markdown_text()
        self.assertIn("Commercial Receipt / Invoice", out)
        self.assertIn("Video Generation: Disabled", out)
        self.assertNotIn("Verified Solution", out)


if __name__ == "__main__":
    unittest.main()
