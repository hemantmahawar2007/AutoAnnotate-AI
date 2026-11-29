"""
Unit tests for AutoAnnotate AI Phase 6 Dynamic Annotation Planner Module.
Tests event generation across all 8 subjects, layout-aware coordinate validity,
timestamp bounds, pedagogical ordering, estimated fallback timelines,
no-answer fabrication rules, and formal schema compliance.
Uses Python standard library unittest.
"""
import unittest

from modules.dynamic_question_understanding import analyze_question_dynamic
from modules.dynamic_annotation_planner import plan_annotations_dynamically
from modules.annotation_schema import (
    validate_annotation_plan,
    AnnotationEventType,
    PedagogicalRole,
)


class TestDynamicAnnotationPlanner(unittest.TestCase):
    """Test suite for the dynamic annotation planner."""

    def test_pythagoras_mathematics_plan(self):
        """Test planning for the Pythagoras question as a dynamic Mathematics case."""
        ocr = (
            "In the right-angled triangle shown below, the two perpendicular sides are 3 cm and 4 cm. "
            "Find the length of the hypotenuse x. Show all working."
        )
        trans = {
            "duration_seconds": 37.71,
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.36, "text": "Hello students."},
                {"id": 1, "start": 1.36, "end": 5.84, "text": "Today we solve a question on the Pythagoras theorem."},
                {"id": 2, "start": 5.84, "end": 8.40, "text": "We are given a right-angled triangle."},
                {"id": 3, "start": 8.40, "end": 12.88, "text": "The perpendicular sides are 3 cm and 4 cm."},
                {"id": 4, "start": 12.88, "end": 15.92, "text": "We need to find the hypotenuse, which is x."},
                {"id": 5, "start": 15.92, "end": 21.68, "text": "According to Pythagoras theorem, x² = 3² + 4²."},
                {"id": 6, "start": 21.68, "end": 25.52, "text": "Now, three square is 9 and four square is 16."},
                {"id": 7, "start": 25.52, "end": 30.16, "text": "x square equals 9 plus 16, which is 25."},
                {"id": 8, "start": 30.16, "end": 34.32, "text": "Taking the square root on both sides, x equals 5 cm."},
                {"id": 9, "start": 34.32, "end": 37.71, "text": "So, our final answer is 5 cm."},
            ],
            "full_text": "Today we solve a question on Pythagoras theorem. x² = 3² + 4² = 25, so x = 5 cm."
        }
        q_under = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)
        plan = plan_annotations_dynamically(q_under, transcript_data=trans)

        # 1. Schema Validation
        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"Plan schema validation failed: {errors}")
        self.assertEqual(len(errors), 0)

        # 2. Subject and Attributes
        self.assertEqual(plan["subject"], "Mathematics")
        self.assertEqual(plan["duration"], 37.71)
        self.assertGreaterEqual(len(plan["events"]), 5)

        # 3. Roles and Ordering
        roles = [e["pedagogical_role"] for e in plan["events"]]
        self.assertIn(PedagogicalRole.INTRODUCTION.value, roles)
        self.assertIn(PedagogicalRole.GIVEN_DATA.value, roles)
        self.assertIn(PedagogicalRole.FINAL_ANSWER.value, roles)

        # 4. Final Answer Check & Traceability
        final_evt = [e for e in plan["events"] if e["pedagogical_role"] == PedagogicalRole.FINAL_ANSWER.value][0]
        self.assertTrue("5 cm" in final_evt["content"] or "5.0 cm" in final_evt["content"])
        self.assertEqual(final_evt["visual_properties"]["source_traceability"], "teacher_transcript_spoken")
        self.assertFalse(final_evt["visual_properties"]["mathematically_verified"])

        # 5. Introduction Timing Check
        intro_evt = [e for e in plan["events"] if e["pedagogical_role"] == PedagogicalRole.INTRODUCTION.value][0]
        self.assertLess(intro_evt["end_time"], plan["duration"])
        self.assertLessEqual(intro_evt["end_time"], 10.0)

    def test_physics_kinematics_plan(self):
        ocr = "A projectile is launched with velocity u = 20 m/s. Calculate the maximum height h."
        trans = {
            "duration_seconds": 25.0,
            "segments": [
                {"id": 0, "start": 0.0, "end": 4.0, "text": "In this physics lesson, we analyze projectile kinematics."},
                {"id": 1, "start": 4.0, "end": 10.0, "text": "The initial velocity is given as 20 m/s."},
                {"id": 2, "start": 10.0, "end": 18.0, "text": "Under gravitational acceleration 9.8 m/s², we use v² = u² - 2gh."},
                {"id": 3, "start": 18.0, "end": 25.0, "text": "The maximum height reached is 20.4 m."},
            ]
        }
        q_under = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)
        plan = plan_annotations_dynamically(q_under, transcript_data=trans)

        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"Physics plan validation failed: {errors}")
        self.assertEqual(plan["subject"], "Physics")
        self.assertEqual(plan["duration"], 25.0)

    def test_chemistry_stoichiometry_plan(self):
        """Test Chemistry planning with semantic role validation and speech timestamp synchronization."""
        ocr = "Calculate the mass of CO2 produced when 16 g of CH4 undergoes combustion: CH4 + 2O2 -> CO2 + 2H2O."
        trans = {
            "duration_seconds": 28.0,
            "segments": [
                {"id": 0, "start": 0.0, "end": 5.0, "text": "In this chemistry problem we examine combustion stoichiometry."},
                {"id": 1, "start": 5.0, "end": 12.0, "text": "We have 16 g of methane as reactant."},
                {"id": 2, "start": 12.0, "end": 20.0, "text": "Using the balanced chemical equation, one mole yields 44 g of carbon dioxide."},
                {"id": 3, "start": 20.0, "end": 28.0, "text": "So our final answer is 44 g."},
            ]
        }
        q_under = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)
        plan = plan_annotations_dynamically(q_under, transcript_data=trans)

        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"Chemistry plan validation failed: {errors}")
        self.assertEqual(plan["subject"], "Chemistry")

        # 1. Verify 16 g is classified as given_data
        given_events = [e for e in plan["events"] if e["pedagogical_role"] == PedagogicalRole.GIVEN_DATA.value]
        self.assertTrue(any("16" in e["content"] for e in given_events), "16 g must be present in given_data events")

        # 2. Verify 44 g is classified as spoken final answer, NOT given_data
        self.assertFalse(any("44" in e["content"] for e in given_events), "44 g must NOT be generated as a given_data event")
        final_events = [e for e in plan["events"] if e["pedagogical_role"] == PedagogicalRole.FINAL_ANSWER.value]
        self.assertEqual(len(final_events), 1)
        self.assertIn("44", final_events[0]["content"])

        # 3. Verify 16 g badge appears during the 5–12 second segment
        g16 = [e for e in given_events if "16" in e["content"]][0]
        self.assertGreaterEqual(g16["start_time"], 5.0)
        self.assertLessEqual(g16["start_time"], 12.0)

        # 4. Verify final answer appears during the 20–28 second segment
        ans_evt = final_events[0]
        self.assertGreaterEqual(ans_evt["start_time"], 20.0)
        self.assertLessEqual(ans_evt["start_time"], 28.0)

        # 5. Check formula statement and calculation steps
        formula_events = [e for e in plan["events"] if e["pedagogical_role"] == PedagogicalRole.FORMULA_STATEMENT.value]
        self.assertTrue(any("CH4" in str(e["content"]) for e in formula_events))
        # Formula should appear during segment 2 (12-20s)
        self.assertGreaterEqual(formula_events[0]["start_time"], 12.0)

    def test_biology_photosynthesis_plan(self):
        ocr = "Explain how light-dependent reactions in chloroplast membranes synthesize ATP."
        trans = {
            "duration_seconds": 20.0,
            "segments": [
                {"id": 0, "start": 0.0, "end": 8.0, "text": "Photosynthesis captures light energy in the thylakoid."},
                {"id": 1, "start": 8.0, "end": 20.0, "text": "Proton gradients drive ATP synthase to generate energy."},
            ]
        }
        q_under = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)
        plan = plan_annotations_dynamically(q_under, transcript_data=trans)

        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"Biology plan validation failed: {errors}")
        self.assertEqual(plan["subject"], "Biology")

    def test_computer_science_plan(self):
        ocr = "Determine the time complexity of binary search on a sorted array: def binary_search(arr): return O(log n)."
        trans = {
            "duration_seconds": 18.0,
            "segments": [
                {"id": 0, "start": 0.0, "end": 6.0, "text": "Binary search is an efficient search algorithm."},
                {"id": 1, "start": 6.0, "end": 18.0, "text": "By halving the search space, time complexity is O(log n)."},
            ]
        }
        q_under = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)
        plan = plan_annotations_dynamically(q_under, transcript_data=trans)

        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"CS plan validation failed: {errors}")
        self.assertEqual(plan["subject"], "Computer Science")

    def test_history_treaty_plan(self):
        ocr = "Describe the geopolitical consequences of the Treaty of Versailles signed in 1919."
        trans = {
            "duration_seconds": 22.0,
            "segments": [
                {"id": 0, "start": 0.0, "end": 10.0, "text": "The Treaty of Versailles formally concluded World War I."},
                {"id": 1, "start": 10.0, "end": 22.0, "text": "It established the League of Nations and redrew European frontiers."},
            ]
        }
        q_under = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)
        plan = plan_annotations_dynamically(q_under, transcript_data=trans)

        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"History plan validation failed: {errors}")
        self.assertEqual(plan["subject"], "History")

    def test_geography_tectonics_plan(self):
        ocr = "Compare divergent and convergent plate boundaries. Identify which produces volcanic arcs."
        trans = {
            "duration_seconds": 24.0,
            "segments": [
                {"id": 0, "start": 0.0, "end": 10.0, "text": "Plate tectonics drives continental drift and seismic activity."},
                {"id": 1, "start": 10.0, "end": 24.0, "text": "Convergent boundaries subduct oceanic crust creating island arcs."},
            ]
        }
        q_under = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)
        plan = plan_annotations_dynamically(q_under, transcript_data=trans)

        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"Geography plan validation failed: {errors}")
        self.assertEqual(plan["subject"], "Geography")

    def test_general_academic_plan(self):
        ocr = "Review the experimental records collected in Table 1 and write a summary paragraph."
        q_under = analyze_question_dynamic(ocr_text=ocr)
        plan = plan_annotations_dynamically(q_under)

        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"General Academic plan validation failed: {errors}")
        self.assertEqual(plan["subject"], "General Academic")
        self.assertTrue(plan["metadata"]["needs_manual_review"])

    def test_missing_transcript_timestamps_fallback(self):
        """Test sequential estimated timeline fallback when speech timestamps are missing."""
        ocr = "Find velocity v = 50 m / 10 s."
        q_under = analyze_question_dynamic(ocr_text=ocr)
        # Pass no transcript data
        plan = plan_annotations_dynamically(q_under, transcript_data=None)

        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"Estimated plan validation failed: {errors}")
        self.assertTrue(plan["metadata"]["timestamps_estimated"])
        self.assertTrue(plan["metadata"]["needs_manual_review"])
        # Check start < end for all events
        for e in plan["events"]:
            self.assertLessEqual(e["start_time"], e["end_time"])
            self.assertLessEqual(e["end_time"], plan["duration"])

    def test_no_fabricated_answers(self):
        """Rule: Never fabricate mathematical results when no answer is stated."""
        ocr = "Explain why the sky appears blue during the day."
        trans = {
            "duration_seconds": 15.0,
            "segments": [
                {"id": 0, "start": 0.0, "end": 15.0, "text": "Rayleigh scattering deflects short blue wavelengths."}
            ]
        }
        q_under = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)
        plan = plan_annotations_dynamically(q_under, transcript_data=trans)

        # There are no numerical results; planner must NOT invent "final answer = 42"
        roles = [e["pedagogical_role"] for e in plan["events"]]
        self.assertNotIn(PedagogicalRole.FINAL_ANSWER.value, roles)

    def test_all_event_coordinates_within_canvas(self):
        """Ensure every planned event coordinate lies strictly within [0, 0, 1600, 900]."""
        ocr = "Solve the equation 2x + 5 = 15."
        q_under = analyze_question_dynamic(ocr_text=ocr)
        plan = plan_annotations_dynamically(q_under)

        for e in plan["events"]:
            coords = e["coordinates"]
            for k in ("rect", "card_rect", "target_region"):
                if k in coords:
                    r = coords[k]
                    self.assertGreaterEqual(r[0], 0)
                    self.assertGreaterEqual(r[1], 0)
                    self.assertLessEqual(r[2], 1600)
                    self.assertLessEqual(r[3], 900)

    def test_no_subtitle_bar_overlap(self):
        """Audit test: Verify that no badges or solution cards collide with the bottom subtitle bar."""
        ocr = "In the triangle with sides 3 cm and 4 cm, calculate hypotenuse x."
        q_under = analyze_question_dynamic(ocr_text=ocr)
        plan = plan_annotations_dynamically(q_under)
        subtitle_top = plan["layout_zones"]["subtitle_bar"][1]

        for e in plan["events"]:
            coords = e["coordinates"]
            for k in ("rect", "card_rect"):
                if k in coords:
                    y2 = coords[k][3]
                    self.assertLessEqual(
                        y2, subtitle_top,
                        f"Event {e['id']} with {k} bottom y2={y2} exceeds or overlaps subtitle_top={subtitle_top}"
                    )

    def test_physics_inclined_plane_plan_and_inverted_bounds_safety(self):
        """Verify that Physics inclined plane question with header bar bounds produces clean, non-inverted plan."""
        ocr = "Physics - Newton’s Laws of Motion A block of mass 5 kg is placed on a frictionless inclined plane making an angle of 30° with the horizontal. Find the acceleration of the block down the plane. Given: m=5kg, θ=30°. Take g = 9.8 m/s²."
        trans = {
            "duration_seconds": 68.9,
            "segments": [
                {"id": 0, "start": 0.0, "end": 6.4, "text": "Today we solve a physics problem based on Newton's Laws."},
                {"id": 1, "start": 6.4, "end": 12.48, "text": "A block of mass 5 kg is placed on an inclined plane. Angle is 30 degrees."},
                {"id": 2, "start": 12.48, "end": 18.64, "text": "We have to find the acceleration down the plane."},
                {"id": 3, "start": 18.64, "end": 25.92, "text": "The formula is at equals g-sign theta."},
                {"id": 4, "start": 25.92, "end": 35.0, "text": "Acceleration equals 9.8 multiplied by sine 30 degrees."},
                {"id": 5, "start": 35.0, "end": 45.0, "text": "Sine 30 degrees is 0.5."},
                {"id": 6, "start": 45.0, "end": 55.0, "text": "Therefore acceleration equals 9.8 multiplied by 0.5."},
                {"id": 7, "start": 55.0, "end": 62.0, "text": "Acceleration equals 4.9 meter per second squared."},
                {"id": 8, "start": 62.0, "end": 68.9, "text": "So, our final answer is 4.9 meter per second squared."},
            ],
            "full_text": "Physics Newton laws. Acceleration equals 4.9 meter per second squared. So the final answer is 4.9 meter per second squared.",
        }
        q_under = analyze_question_dynamic(ocr_text=ocr, transcript_data=trans)
        # Simulate header bounding box from OCR/image analysis [25, 20, 1511, 144]
        q_under["image_regions"]["diagram_bounds"] = [25, 20, 1511, 144]

        plan = plan_annotations_dynamically(q_under, transcript_segments=trans["segments"], total_duration=68.9)
        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"Plan validation failed with errors: {errors}")
        self.assertEqual(len(errors), 0)

        # Check final answer content does NOT mention Hypotenuse
        final_evt = [e for e in plan["events"] if e["pedagogical_role"] == PedagogicalRole.FINAL_ANSWER.value][0]
        self.assertNotIn("Hypotenuse", final_evt["content"])
        self.assertIn("4.9", final_evt["content"])
        self.assertIn("a =", final_evt["content"])



if __name__ == "__main__":
    unittest.main()
