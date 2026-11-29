"""
Unit tests for AutoAnnotate AI Phase 6 Annotation Schema and Validation Module.
Tests formal schema constraints, coordinate bounds checking, timestamp ordering,
all 10 event types, failure cases, and the canonical Pythagoras reference plan.
Uses Python's standard library unittest (zero extra dependencies).
"""
import unittest
import tempfile
from pathlib import Path

from modules.annotation_schema import (
    AnnotationEventType,
    PedagogicalRole,
    validate_coordinates,
    validate_visual_properties,
    validate_annotation_event,
    validate_annotation_plan,
    create_annotation_event,
    create_empty_annotation_plan,
    build_pythagoras_reference_plan,
    save_annotation_plan,
    load_annotation_plan,
    DEFAULT_CANVAS_WIDTH,
    DEFAULT_CANVAS_HEIGHT,
)


class TestAnnotationCoordinates(unittest.TestCase):
    """Tests for spatial coordinate validation and canvas bounds checking."""

    def test_valid_rect_coordinates(self):
        coords = {"rect": [100, 200, 500, 400]}
        valid, errors = validate_coordinates(coords, 1600, 900)
        self.assertTrue(valid)
        self.assertEqual(len(errors), 0)

    def test_valid_points_coordinates(self):
        coords = {"points": [[100, 100], [200, 300], [400, 200]]}
        valid, errors = validate_coordinates(coords, 1600, 900)
        self.assertTrue(valid)
        self.assertEqual(len(errors), 0)

    def test_valid_vector_coordinates(self):
        coords = {"start": [50, 50], "end": [500, 500]}
        valid, errors = validate_coordinates(coords, 1600, 900)
        self.assertTrue(valid)
        self.assertEqual(len(errors), 0)

    def test_valid_center_radius_coordinates(self):
        coords = {"center": [400, 400], "radius": 50}
        valid, errors = validate_coordinates(coords, 1600, 900)
        self.assertTrue(valid)
        self.assertEqual(len(errors), 0)

    def test_valid_bbox_coordinates(self):
        coords = {"bbox": [100, 100, 400, 300]}
        valid, errors = validate_coordinates(coords, 1600, 900)
        self.assertTrue(valid)
        self.assertEqual(len(errors), 0)

    def test_inverted_rect_bounds(self):
        coords = {"rect": [500, 200, 100, 400]}  # x1 > x2
        valid, errors = validate_coordinates(coords, 1600, 900)
        self.assertFalse(valid)
        self.assertTrue(any("inverted bounds" in e.lower() for e in errors))

    def test_out_of_bounds_coordinates(self):
        coords = {"rect": [1500, 200, 1700, 400]}  # x2 exceeds 1600
        valid, errors = validate_coordinates(coords, 1600, 900)
        self.assertFalse(valid)
        self.assertTrue(any("exceeds canvas dimensions" in e.lower() for e in errors))

    def test_negative_coordinates(self):
        coords = {"points": [[-10, 50], [200, 300]]}
        valid, errors = validate_coordinates(coords, 1600, 900)
        self.assertFalse(valid)
        self.assertTrue(any("out of canvas bounds" in e.lower() for e in errors))

    def test_empty_coordinates(self):
        valid, errors = validate_coordinates({}, 1600, 900)
        self.assertFalse(valid)
        self.assertTrue(any("empty" in e.lower() for e in errors))


class TestAnnotationEvents(unittest.TestCase):
    """Tests for single annotation event schema validation."""

    def test_valid_event_creation(self):
        evt = create_annotation_event(
            event_id="evt_test_01",
            event_type=AnnotationEventType.TEXT,
            start_time=1.0,
            end_time=5.0,
            coordinates={"rect": [100, 100, 400, 200]},
            content="Hello Class!",
            visual_properties={"font_size": 24, "text_color": [255, 255, 255, 255]},
            pedagogical_role=PedagogicalRole.INTRODUCTION,
        )
        valid, errors = validate_annotation_event(evt)
        self.assertTrue(valid, f"Validation failed: {errors}")
        self.assertEqual(len(errors), 0)

    def test_all_10_event_types_are_supported(self):
        expected_types = [
            AnnotationEventType.TEXT,
            AnnotationEventType.EQUATION,
            AnnotationEventType.HIGHLIGHT,
            AnnotationEventType.ARROW,
            AnnotationEventType.LINE,
            AnnotationEventType.SHAPE,
            AnnotationEventType.DIAGRAM,
            AnnotationEventType.LABEL,
            AnnotationEventType.GRAPH,
            AnnotationEventType.STEP_EXPLANATION,
        ]
        self.assertEqual(len(expected_types), 10)

        for idx, evt_type in enumerate(expected_types):
            content = f"Content for {evt_type.value}"
            if evt_type == AnnotationEventType.EQUATION:
                content = "F = m * a"
            elif evt_type == AnnotationEventType.STEP_EXPLANATION:
                content = {"step_number": 1, "equation": "v = u + at"}

            evt = create_annotation_event(
                event_id=f"evt_{idx}",
                event_type=evt_type,
                start_time=0.0,
                end_time=10.0,
                coordinates={"rect": [100, 100, 300, 200]},
                content=content,
                visual_properties={"stroke_width": 2},
                pedagogical_role=PedagogicalRole.CALCULATION_STEP,
            )
            valid, errors = validate_annotation_event(evt)
            self.assertTrue(valid, f"Failed for event type: {evt_type.value}: {errors}")

    def test_invalid_event_type(self):
        evt = {
            "id": "evt_bad_type",
            "type": "unsupported_magic_type",
            "start_time": 0.0,
            "end_time": 5.0,
            "coordinates": {"rect": [100, 100, 200, 200]},
            "content": "Test",
            "visual_properties": {},
            "pedagogical_role": "general",
        }
        valid, errors = validate_annotation_event(evt)
        self.assertFalse(valid)
        self.assertTrue(any("invalid event type" in e.lower() for e in errors))

    def test_inverted_timestamps(self):
        evt = create_annotation_event(
            event_id="evt_time_error",
            event_type=AnnotationEventType.TEXT,
            start_time=10.5,
            end_time=5.0,  # start > end
            coordinates={"rect": [100, 100, 200, 200]},
            content="Time reversal test",
        )
        valid, errors = validate_annotation_event(evt)
        self.assertFalse(valid)
        self.assertTrue(any("start_time" in e.lower() and "end_time" in e.lower() for e in errors))

    def test_negative_timestamp(self):
        evt = create_annotation_event(
            event_id="evt_neg_time",
            event_type=AnnotationEventType.TEXT,
            start_time=-2.0,
            end_time=5.0,
            coordinates={"rect": [100, 100, 200, 200]},
            content="Negative time test",
        )
        valid, errors = validate_annotation_event(evt)
        self.assertFalse(valid)
        self.assertTrue(any("negative" in e.lower() for e in errors))

    def test_missing_content_on_text_event(self):
        evt = create_annotation_event(
            event_id="evt_no_content",
            event_type=AnnotationEventType.TEXT,
            start_time=1.0,
            end_time=5.0,
            coordinates={"rect": [100, 100, 200, 200]},
            content="",  # empty text
        )
        valid, errors = validate_annotation_event(evt)
        self.assertFalse(valid)
        self.assertTrue(any("requires non-empty text content" in e.lower() for e in errors))


class TestAnnotationPlan(unittest.TestCase):
    """Tests for full AnnotationPlan validation and serialization."""

    def test_pythagoras_reference_plan_validity(self):
        """Verify that the canonical reference Pythagoras plan is 100% compliant with the schema."""
        plan = build_pythagoras_reference_plan()
        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid, f"Pythagoras reference plan failed validation: {errors}")
        self.assertEqual(len(errors), 0)

        # Assert key attributes
        self.assertEqual(plan["subject"], "Mathematics")
        self.assertEqual(plan["topic"], "Pythagoras Theorem / Right-angled Triangle")
        self.assertEqual(plan["duration"], 37.71)
        self.assertEqual(len(plan["events"]), 10)
        self.assertIn("question_statement", plan["layout_zones"])
        self.assertIn("solution_card", plan["layout_zones"])

    def test_empty_plan_validity(self):
        plan = create_empty_annotation_plan(
            plan_id="plan_physics_001",
            subject="Physics",
            topic="Newton's Second Law",
            confidence=0.92,
            duration=45.0,
        )
        valid, errors = validate_annotation_plan(plan)
        self.assertTrue(valid)
        self.assertEqual(len(errors), 0)

    def test_duplicate_event_ids_rejected(self):
        plan = create_empty_annotation_plan(
            plan_id="plan_dup_test",
            subject="Chemistry",
            topic="Balancing Reactions",
        )
        # Add two events with the exact same ID
        evt1 = create_annotation_event("evt_same", AnnotationEventType.TEXT, 0.0, 5.0, {"rect": [0, 0, 100, 100]}, "Event 1")
        evt2 = create_annotation_event("evt_same", AnnotationEventType.TEXT, 5.0, 10.0, {"rect": [0, 0, 100, 100]}, "Event 2")
        plan["events"] = [evt1, evt2]

        valid, errors = validate_annotation_plan(plan)
        self.assertFalse(valid)
        self.assertTrue(any("duplicate event id detected" in e.lower() for e in errors))

    def test_invalid_confidence_range(self):
        plan = create_empty_annotation_plan("plan_test", "Biology", "Mitosis", confidence=1.45)
        valid, errors = validate_annotation_plan(plan)
        self.assertFalse(valid)
        self.assertTrue(any("confidence" in e.lower() for e in errors))

    def test_missing_plan_header_fields(self):
        plan = {"plan_id": "incomplete_plan", "events": []}
        valid, errors = validate_annotation_plan(plan)
        self.assertFalse(valid)
        self.assertTrue(any("missing required plan field" in e.lower() for e in errors))

    def test_plan_save_and_load(self):
        """Test persisting a plan to JSON and loading it back cleanly."""
        original_plan = build_pythagoras_reference_plan()

        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "test_plan.json"
            saved_path = save_annotation_plan(original_plan, file_path)
            self.assertTrue(saved_path.exists())

            loaded_plan = load_annotation_plan(saved_path)
            self.assertEqual(loaded_plan["plan_id"], original_plan["plan_id"])
            self.assertEqual(loaded_plan["subject"], original_plan["subject"])
            self.assertEqual(len(loaded_plan["events"]), len(original_plan["events"]))

            # Loaded plan should also pass full validation
            valid, errors = validate_annotation_plan(loaded_plan)
            self.assertTrue(valid)
            self.assertEqual(len(errors), 0)


if __name__ == "__main__":
    unittest.main()
