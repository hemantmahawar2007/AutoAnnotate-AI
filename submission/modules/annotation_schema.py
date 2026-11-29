"""
Reusable Annotation Event JSON Schema and Validation Module for AutoAnnotate AI (Phase 6).
Provides a subject-agnostic, extensible specification for educational whiteboard annotations,
supporting 10 core event types, temporal speech synchronization, spatial canvas boundaries,
visual properties, and pedagogical roles.
"""
from enum import Enum
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import json


class AnnotationEventType(str, Enum):
    """Supported whiteboard annotation event types."""
    TEXT = "text"
    EQUATION = "equation"
    HIGHLIGHT = "highlight"
    ARROW = "arrow"
    LINE = "line"
    SHAPE = "shape"
    DIAGRAM = "diagram"
    LABEL = "label"
    GRAPH = "graph"
    STEP_EXPLANATION = "step_explanation"


class PedagogicalRole(str, Enum):
    """Educational purpose of an annotation event."""
    INTRODUCTION = "introduction"
    QUESTION_PROMPT = "question_prompt"
    GIVEN_DATA = "given_data"
    DIAGRAM_HIGHLIGHT = "diagram_highlight"
    FORMULA_STATEMENT = "formula_statement"
    CALCULATION_STEP = "calculation_step"
    FINAL_ANSWER = "final_answer"
    SUMMARY = "summary"
    CALLOUT = "callout"
    GENERAL = "general"


# Supported Subjects Taxonomy (Phase 6)
VALID_SUBJECTS = {
    "Mathematics",
    "Physics",
    "Chemistry",
    "Biology",
    "Computer Science",
    "History",
    "Geography",
    "General Academic",
    "Non-Educational Document",
    "Unknown / Needs Review",
}

DEFAULT_CANVAS_WIDTH = 1600
DEFAULT_CANVAS_HEIGHT = 900


# =====================================================================
# Formal JSON Schema Specifications (JSON Schema Draft-07 compatible)
# =====================================================================

ANNOTATION_EVENT_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "AnnotationEvent",
    "type": "object",
    "required": [
        "id",
        "type",
        "start_time",
        "end_time",
        "coordinates",
        "content",
        "visual_properties",
        "pedagogical_role",
    ],
    "properties": {
        "id": {
            "type": "string",
            "minLength": 1,
            "description": "Unique identifier for this annotation event",
        },
        "type": {
            "type": "string",
            "enum": [t.value for t in AnnotationEventType],
            "description": "Visual event type",
        },
        "start_time": {
            "type": "number",
            "minimum": 0.0,
            "description": "Speech synchronization start time in seconds",
        },
        "end_time": {
            "type": "number",
            "minimum": 0.0,
            "description": "Speech synchronization end time in seconds (must be >= start_time)",
        },
        "coordinates": {
            "type": "object",
            "description": "Spatial position or bounding layout on the canvas",
        },
        "content": {
            "description": "Text, formula, dict, or structured content to be displayed",
        },
        "visual_properties": {
            "type": "object",
            "description": "Styling: colors, stroke width, opacity, pulse effect, fonts",
        },
        "pedagogical_role": {
            "type": "string",
            "description": "Educational objective of the event (e.g. given_data, calculation_step)",
        },
    },
    "additionalProperties": True,
}

ANNOTATION_PLAN_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "AnnotationPlan",
    "type": "object",
    "required": [
        "plan_id",
        "subject",
        "topic",
        "confidence",
        "canvas",
        "duration",
        "layout_zones",
        "events",
    ],
    "properties": {
        "plan_id": {
            "type": "string",
            "minLength": 1,
            "description": "Unique identifier for the annotation plan",
        },
        "subject": {
            "type": "string",
            "description": "Academic subject (e.g. Mathematics, Physics, Chemistry, etc.)",
        },
        "topic": {
            "type": "string",
            "description": "Specific educational concept or chapter",
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Subject/question analysis confidence score",
        },
        "canvas": {
            "type": "object",
            "required": ["width", "height"],
            "properties": {
                "width": {"type": "integer", "minimum": 100},
                "height": {"type": "integer", "minimum": 100},
            },
        },
        "duration": {
            "type": "number",
            "minimum": 0.1,
            "description": "Total duration of the audio/video in seconds",
        },
        "layout_zones": {
            "type": "object",
            "description": "Spatial bounding boxes reserved for question, diagram, cards, subtitles",
        },
        "events": {
            "type": "array",
            "items": ANNOTATION_EVENT_SCHEMA,
            "description": "Chronological or synchronized whiteboard annotation events",
        },
        "metadata": {
            "type": "object",
            "description": "Optional metadata including creation time, source files, version",
        },
    },
    "additionalProperties": True,
}


# =====================================================================
# Coordinate & Visual Property Validators
# =====================================================================

def _is_number(val: Any) -> bool:
    """Check if a value is an int or float and not NaN or boolean."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and not (val != val)


def validate_coordinates(
    coords: Any,
    canvas_w: int = DEFAULT_CANVAS_WIDTH,
    canvas_h: int = DEFAULT_CANVAS_HEIGHT,
) -> Tuple[bool, List[str]]:
    """
    Validate that event coordinates conform to valid spatial formats and fall within canvas bounds.

    Supported coordinate formats:
    - {"rect": [x1, y1, x2, y2]}
    - {"bbox": [x, y, w, h]}
    - {"card_rect": [x1, y1, x2, y2]}
    - {"target_region": [x1, y1, x2, y2]}
    - {"points": [[x1, y1], [x2, y2], ...]}
    - {"start": [x1, y1], "end": [x2, y2]}
    - {"center": [x, y], "radius": r}
    - {"x": x, "y": y, "width": w, "height": h}
    - {"x": x, "y": y} (point/anchor)

    Args:
        coords: Coordinates data object.
        canvas_w: Canvas width in pixels.
        canvas_h: Canvas height in pixels.

    Returns:
        Tuple of (is_valid, list_of_error_strings).
    """
    errors: List[str] = []

    if not isinstance(coords, dict):
        return False, ["Coordinates must be a dictionary."]

    if not coords:
        return False, ["Coordinates dictionary cannot be empty."]

    def check_point(pt: Any, name: str = "Point"):
        if not (isinstance(pt, (list, tuple)) and len(pt) >= 2):
            errors.append(f"{name} must be a 2-element list/tuple of numbers.")
            return
        x, y = pt[0], pt[1]
        if not (_is_number(x) and _is_number(y)):
            errors.append(f"{name} coordinates ({x}, {y}) must be numeric.")
            return
        if not (0 <= x <= canvas_w):
            errors.append(f"{name} x-coordinate {x} is out of canvas bounds [0, {canvas_w}].")
        if not (0 <= y <= canvas_h):
            errors.append(f"{name} y-coordinate {y} is out of canvas bounds [0, {canvas_h}].")

    def check_rect(rect: Any, name: str = "Rectangle"):
        if not (isinstance(rect, (list, tuple)) and len(rect) == 4):
            errors.append(f"{name} must be a list/tuple of 4 numbers [x1, y1, x2, y2].")
            return
        x1, y1, x2, y2 = rect
        if not all(_is_number(v) for v in (x1, y1, x2, y2)):
            errors.append(f"{name} values [{x1}, {y1}, {x2}, {y2}] must be numeric.")
            return
        if x1 > x2 or y1 > y2:
            errors.append(f"{name} inverted bounds: [x1={x1}, y1={y1}, x2={x2}, y2={y2}]. x1 <= x2 and y1 <= y2 required.")
        if x1 < 0 or x2 > canvas_w or y1 < 0 or y2 > canvas_h:
            errors.append(f"{name} [{x1}, {y1}, {x2}, {y2}] exceeds canvas dimensions [{canvas_w}x{canvas_h}].")

    # Inspect format variants
    matched_format = False

    for rect_key in ("rect", "card_rect", "target_region"):
        if rect_key in coords:
            matched_format = True
            check_rect(coords[rect_key], name=rect_key)

    if "bbox" in coords:
        matched_format = True
        bbox = coords["bbox"]
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and all(_is_number(v) for v in bbox):
            check_rect([bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]], name="bbox")
        else:
            errors.append("bbox must be a 4-number list [x, y, width, height].")

    if "points" in coords:
        matched_format = True
        pts = coords["points"]
        if not isinstance(pts, (list, tuple)) or len(pts) < 2:
            errors.append("points must be a list/tuple of at least 2 coordinate points.")
        else:
            for i, p in enumerate(pts):
                check_point(p, name=f"Point[{i}]")

    if "start" in coords or "end" in coords:
        matched_format = True
        if "start" in coords:
            check_point(coords["start"], name="start point")
        else:
            errors.append("Missing 'start' point in vector coordinates.")
        if "end" in coords:
            check_point(coords["end"], name="end point")
        else:
            errors.append("Missing 'end' point in vector coordinates.")

    if "center" in coords:
        matched_format = True
        check_point(coords["center"], name="center point")
        if "radius" in coords:
            if not (_is_number(coords["radius"]) and coords["radius"] > 0):
                errors.append("radius must be a positive number.")

    if "x" in coords and "y" in coords:
        matched_format = True
        check_point([coords["x"], coords["y"]], name="Point (x, y)")
        if "width" in coords and "height" in coords:
            w_val, h_val = coords["width"], coords["height"]
            if not (_is_number(w_val) and _is_number(h_val) and w_val >= 0 and h_val >= 0):
                errors.append("width and height must be non-negative numbers.")
            elif coords["x"] + w_val > canvas_w or coords["y"] + h_val > canvas_h:
                errors.append(f"Bounding area ({coords['x']} + {w_val}, {coords['y']} + {h_val}) exceeds canvas.")

    if not matched_format:
        errors.append(
            f"Unrecognized coordinates schema: {list(coords.keys())}. "
            "Expected one of: 'rect', 'card_rect', 'target_region', 'bbox', 'points', 'start'/'end', 'center', or 'x'/'y'."
        )

    return len(errors) == 0, errors


def validate_visual_properties(props: Any) -> Tuple[bool, List[str]]:
    """
    Validate event visual properties (colors, stroke width, opacity, pulse effect).

    Args:
        props: Visual properties dictionary.

    Returns:
        Tuple of (is_valid, list_of_error_strings).
    """
    errors: List[str] = []

    if not isinstance(props, dict):
        return False, ["visual_properties must be a dictionary."]

    def check_color(color_val: Any, name: str):
        if color_val is None:
            return
        if isinstance(color_val, (list, tuple)):
            if len(color_val) not in (3, 4):
                errors.append(f"{name} list/tuple must have 3 (RGB) or 4 (RGBA) elements.")
            elif not all(_is_number(c) and 0 <= c <= 255 for c in color_val):
                errors.append(f"{name} channels must be integers or floats between 0 and 255.")
        elif isinstance(color_val, str):
            if not (color_val.startswith("#") and len(color_val) in (4, 7, 9)):
                errors.append(f"{name} hex string '{color_val}' must be formatted as #RGB, #RRGGBB, or #RRGGBBAA.")
        else:
            errors.append(f"{name} must be an RGBA list/tuple or hex color string.")

    for col_key in ("stroke_color", "fill_color", "text_color", "glow_color", "outline_color"):
        if col_key in props:
            check_color(props[col_key], col_key)

    if "stroke_width" in props:
        if not (_is_number(props["stroke_width"]) and props["stroke_width"] >= 0):
            errors.append("stroke_width must be a non-negative number.")

    if "font_size" in props:
        if not (_is_number(props["font_size"]) and props["font_size"] > 0):
            errors.append("font_size must be a positive number.")

    if "opacity" in props:
        if not (_is_number(props["opacity"]) and 0.0 <= props["opacity"] <= 1.0):
            errors.append(f"opacity {props['opacity']} must be between 0.0 and 1.0.")

    if "pulse" in props:
        if not isinstance(props["pulse"], bool):
            errors.append("pulse must be a boolean.")

    return len(errors) == 0, errors


# =====================================================================
# Main Event & Plan Validators
# =====================================================================

def validate_annotation_event(
    event: Dict[str, Any],
    canvas_w: int = DEFAULT_CANVAS_WIDTH,
    canvas_h: int = DEFAULT_CANVAS_HEIGHT,
    max_duration: Optional[float] = None,
) -> Tuple[bool, List[str]]:
    """
    Validate a single annotation event dictionary against the formal specification.

    Checks:
    1. Presence of all mandatory fields: id, type, start_time, end_time, coordinates, content, visual_properties, pedagogical_role.
    2. Event type is one of the 10 supported types.
    3. Start and end timestamps are valid numbers, start >= 0, and start <= end.
    4. Coordinates are valid and within canvas boundaries.
    5. Content is present and valid for the given event type.
    6. Visual properties conform to styling rules.

    Args:
        event: Annotation event dictionary.
        canvas_w: Canvas width in pixels.
        canvas_h: Canvas height in pixels.
        max_duration: Optional overall audio duration to catch out-of-range timestamps.

    Returns:
        Tuple of (is_valid, list_of_error_strings).
    """
    errors: List[str] = []

    if not isinstance(event, dict):
        return False, ["Event must be a dictionary."]

    # 1. Required Fields Check
    required_fields = [
        "id",
        "type",
        "start_time",
        "end_time",
        "coordinates",
        "content",
        "visual_properties",
        "pedagogical_role",
    ]
    for rf in required_fields:
        if rf not in event:
            errors.append(f"Missing required event field: '{rf}'.")

    if errors:
        return False, errors

    # 2. Event ID Validation
    event_id = event.get("id")
    if not (isinstance(event_id, str) and event_id.strip()):
        errors.append("Event 'id' must be a non-empty string.")

    # 3. Event Type Validation
    event_type = event.get("type")
    valid_type_values = {t.value for t in AnnotationEventType}
    if event_type not in valid_type_values:
        errors.append(f"Invalid event type '{event_type}'. Must be one of: {sorted(list(valid_type_values))}.")

    # 4. Timestamp Range Validation
    start_time = event.get("start_time")
    end_time = event.get("end_time")

    if not _is_number(start_time):
        errors.append(f"'start_time' must be a non-negative number, got: {type(start_time).__name__}.")
    elif start_time < 0.0:
        errors.append(f"'start_time' cannot be negative ({start_time}).")

    if not _is_number(end_time):
        errors.append(f"'end_time' must be a non-negative number, got: {type(end_time).__name__}.")
    elif end_time < 0.0:
        errors.append(f"'end_time' cannot be negative ({end_time}).")

    if _is_number(start_time) and _is_number(end_time):
        if start_time > end_time:
            errors.append(f"Invalid timestamp sequence: start_time ({start_time}s) > end_time ({end_time}s).")
        if max_duration is not None and max_duration > 0:
            if start_time > max_duration + 5.0:
                errors.append(f"Event start_time ({start_time}s) significantly exceeds total duration ({max_duration}s).")

    # 5. Coordinates Validation
    coords_valid, coord_errors = validate_coordinates(event.get("coordinates"), canvas_w, canvas_h)
    if not coords_valid:
        errors.extend(coord_errors)

    # 6. Content Validation
    content = event.get("content")
    if event_type in (AnnotationEventType.TEXT.value, AnnotationEventType.LABEL.value):
        if content is None or (isinstance(content, str) and not content.strip()):
            errors.append(f"Event type '{event_type}' requires non-empty text content.")
    elif event_type == AnnotationEventType.EQUATION.value:
        if content is None or (isinstance(content, str) and not content.strip()) and not isinstance(content, dict):
            errors.append("Event type 'equation' requires formula string or structured equation dictionary.")
    elif event_type == AnnotationEventType.STEP_EXPLANATION.value:
        if content is None or (isinstance(content, (str, dict)) and not content):
            errors.append("Event type 'step_explanation' requires step content string or dictionary.")

    # 7. Visual Properties Validation
    vis_valid, vis_errors = validate_visual_properties(event.get("visual_properties"))
    if not vis_valid:
        errors.extend(vis_errors)

    # 8. Pedagogical Role Validation
    ped_role = event.get("pedagogical_role")
    if not (isinstance(ped_role, str) and ped_role.strip()):
        errors.append("'pedagogical_role' must be a non-empty string.")

    return len(errors) == 0, errors


def validate_annotation_plan(plan: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate a complete AnnotationPlan against the formal schema specification.

    Checks:
    1. Plan header fields: plan_id, subject, topic, confidence, canvas, duration, layout_zones, events.
    2. Confidence score between 0.0 and 1.0.
    3. Canvas dimensions are valid positive integers.
    4. Duration is a positive number.
    5. Layout zones are properly defined non-empty bounding rectangles.
    6. Event IDs are strictly unique within the plan.
    7. Every event is valid according to validate_annotation_event.

    Args:
        plan: Annotation plan dictionary.

    Returns:
        Tuple of (is_valid, list_of_error_strings).
    """
    errors: List[str] = []

    if not isinstance(plan, dict):
        return False, ["Annotation plan must be a dictionary."]

    required_fields = [
        "plan_id",
        "subject",
        "topic",
        "confidence",
        "canvas",
        "duration",
        "layout_zones",
        "events",
    ]
    for rf in required_fields:
        if rf not in plan:
            errors.append(f"Missing required plan field: '{rf}'.")

    if errors:
        return False, errors

    # 1. Plan ID
    plan_id = plan.get("plan_id")
    if not (isinstance(plan_id, str) and plan_id.strip()):
        errors.append("plan_id must be a non-empty string.")

    # 2. Subject & Topic
    subject = plan.get("subject")
    if not (isinstance(subject, str) and subject.strip()):
        errors.append("subject must be a non-empty string.")

    topic = plan.get("topic")
    if not (isinstance(topic, str) and topic.strip()):
        errors.append("topic must be a non-empty string.")

    # 3. Confidence
    confidence = plan.get("confidence")
    if not (_is_number(confidence) and 0.0 <= confidence <= 1.0):
        errors.append(f"confidence must be a number between 0.0 and 1.0, got: {confidence}.")

    # 4. Canvas Dimensions
    canvas = plan.get("canvas")
    canvas_w = DEFAULT_CANVAS_WIDTH
    canvas_h = DEFAULT_CANVAS_HEIGHT
    if not isinstance(canvas, dict):
        errors.append("canvas must be a dictionary with 'width' and 'height'.")
    else:
        w = canvas.get("width")
        h = canvas.get("height")
        if not (isinstance(w, int) and w >= 100):
            errors.append(f"canvas width must be an integer >= 100, got: {w}.")
        else:
            canvas_w = w
        if not (isinstance(h, int) and h >= 100):
            errors.append(f"canvas height must be an integer >= 100, got: {h}.")
        else:
            canvas_h = h

    # 5. Duration
    duration = plan.get("duration")
    if not (_is_number(duration) and duration > 0.0):
        errors.append(f"duration must be a positive number of seconds, got: {duration}.")
    valid_duration = float(duration) if _is_number(duration) else None

    # 6. Layout Zones
    layout_zones = plan.get("layout_zones")
    if not isinstance(layout_zones, dict):
        errors.append("layout_zones must be a dictionary of named bounding boxes.")
    else:
        for zone_name, zone_rect in layout_zones.items():
            if not (isinstance(zone_rect, (list, tuple)) and len(zone_rect) == 4):
                errors.append(f"layout_zone '{zone_name}' must be a 4-number rectangle [x1, y1, x2, y2].")
            elif not all(_is_number(v) for v in zone_rect):
                errors.append(f"layout_zone '{zone_name}' rectangle values must be numeric.")
            else:
                x1, y1, x2, y2 = zone_rect
                if x1 > x2 or y1 > y2:
                    errors.append(f"layout_zone '{zone_name}' has inverted coordinates: [{x1}, {y1}, {x2}, {y2}].")
                if x1 < 0 or x2 > canvas_w or y1 < 0 or y2 > canvas_h:
                    errors.append(f"layout_zone '{zone_name}' [{x1}, {y1}, {x2}, {y2}] exceeds canvas bounds.")

    # 7. Events Validation & Unique ID Check
    events = plan.get("events")
    if not isinstance(events, list):
        errors.append("events must be a list of annotation event dictionaries.")
    else:
        seen_ids = set()
        for idx, evt in enumerate(events):
            if not isinstance(evt, dict):
                errors.append(f"Event at index {idx} must be a dictionary.")
                continue

            evt_id = evt.get("id")
            if evt_id in seen_ids:
                errors.append(f"Duplicate event id detected: '{evt_id}' at index {idx}.")
            elif evt_id:
                seen_ids.add(evt_id)

            evt_valid, evt_errors = validate_annotation_event(
                evt,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                max_duration=valid_duration,
            )
            if not evt_valid:
                for err in evt_errors:
                    errors.append(f"Event '{evt_id or idx}': {err}")

    return len(errors) == 0, errors


# =====================================================================
# Factory & Reference Construction Helpers
# =====================================================================

def create_annotation_event(
    event_id: str,
    event_type: Union[AnnotationEventType, str],
    start_time: float,
    end_time: float,
    coordinates: Dict[str, Any],
    content: Any,
    visual_properties: Optional[Dict[str, Any]] = None,
    pedagogical_role: Union[PedagogicalRole, str] = PedagogicalRole.GENERAL,
) -> Dict[str, Any]:
    """Helper to construct a validated annotation event dictionary."""
    t_val = event_type.value if isinstance(event_type, AnnotationEventType) else str(event_type)
    r_val = pedagogical_role.value if isinstance(pedagogical_role, PedagogicalRole) else str(pedagogical_role)

    # Auto-sanitize rectangular coordinates to prevent inverted bounds (defense-in-depth)
    safe_coords = dict(coordinates) if isinstance(coordinates, dict) else coordinates
    if isinstance(safe_coords, dict):
        for r_key in ("rect", "card_rect", "target_region"):
            if r_key in safe_coords and isinstance(safe_coords[r_key], (list, tuple)) and len(safe_coords[r_key]) == 4:
                rx1, ry1, rx2, ry2 = safe_coords[r_key]
                if _is_number(rx1) and _is_number(rx2):
                    rx1, rx2 = min(rx1, rx2), max(rx1, rx2)
                if _is_number(ry1) and _is_number(ry2):
                    ry1, ry2 = min(ry1, ry2), max(ry1, ry2)
                safe_coords[r_key] = [rx1, ry1, rx2, ry2]

    return {
        "id": event_id,
        "type": t_val,
        "start_time": float(start_time),
        "end_time": float(end_time),
        "coordinates": safe_coords,
        "content": content,
        "visual_properties": visual_properties or {},
        "pedagogical_role": r_val,
    }


def create_empty_annotation_plan(
    plan_id: str,
    subject: str,
    topic: str,
    confidence: float = 1.0,
    width: int = DEFAULT_CANVAS_WIDTH,
    height: int = DEFAULT_CANVAS_HEIGHT,
    duration: float = 30.0,
    layout_zones: Optional[Dict[str, List[int]]] = None,
) -> Dict[str, Any]:
    """Helper to construct an empty valid AnnotationPlan."""
    default_zones = {
        "question_statement": [120, 270, 880, 510],
        "diagram": [850, 410, 1350, 780],
        "solution_card": [905, 242, 1515, 404],
        "subtitle_bar": [0, 835, 1600, 900],
    }
    return {
        "plan_id": plan_id,
        "subject": subject,
        "topic": topic,
        "confidence": float(confidence),
        "canvas": {"width": int(width), "height": int(height)},
        "duration": float(duration),
        "layout_zones": layout_zones or default_zones,
        "events": [],
        "metadata": {
            "schema_version": "1.0",
            "generator": "AutoAnnotate AI Phase 6 Planner",
        },
    }


def build_pythagoras_reference_plan() -> Dict[str, Any]:
    """
    Construct the canonical reference AnnotationPlan for the Pythagoras 3-4-x problem.
    Used for regression testing and schema validation, preserving Phase 4 behavior
    without hardcoding it in the global pipeline.
    """
    plan = create_empty_annotation_plan(
        plan_id="reference_math_pythagoras_345",
        subject="Mathematics",
        topic="Pythagoras Theorem / Right-angled Triangle",
        confidence=0.96,
        duration=37.71,
    )

    # 1. Triangle Diagram Outline (Shape event)
    plan["events"].append(
        create_annotation_event(
            event_id="evt_diag_triangle",
            event_type=AnnotationEventType.SHAPE,
            start_time=5.84,
            end_time=37.71,
            coordinates={"points": [[929, 412], [929, 690], [1304, 690]]},
            content={"shape_name": "right_angled_triangle"},
            visual_properties={
                "stroke_color": [14, 165, 233, 230],
                "stroke_width": 4,
                "pulse": True,
            },
            pedagogical_role=PedagogicalRole.DIAGRAM_HIGHLIGHT,
        )
    )

    # 2. Right-angle 90° Marker (Diagram event)
    plan["events"].append(
        create_annotation_event(
            event_id="evt_diag_marker",
            event_type=AnnotationEventType.DIAGRAM,
            start_time=5.84,
            end_time=37.71,
            coordinates={"rect": [929, 652, 967, 690]},
            content="90°",
            visual_properties={
                "stroke_color": [56, 189, 248, 255],
                "stroke_width": 3,
                "text_color": [56, 189, 248, 255],
            },
            pedagogical_role=PedagogicalRole.DIAGRAM_HIGHLIGHT,
        )
    )

    # 3. Side a = 3 cm Callout Badge (Label event)
    plan["events"].append(
        create_annotation_event(
            event_id="evt_side_a",
            event_type=AnnotationEventType.LABEL,
            start_time=8.40,
            end_time=37.71,
            coordinates={"rect": [945, 534, 1055, 566]},
            content="a = 3 cm",
            visual_properties={
                "fill_color": [15, 23, 42, 235],
                "stroke_color": [245, 158, 11, 245],
                "text_color": [253, 224, 71, 255],
                "stroke_width": 2,
            },
            pedagogical_role=PedagogicalRole.GIVEN_DATA,
        )
    )

    # 4. Side b = 4 cm Callout Badge (Label event)
    plan["events"].append(
        create_annotation_event(
            event_id="evt_side_b",
            event_type=AnnotationEventType.LABEL,
            start_time=8.40,
            end_time=37.71,
            coordinates={"rect": [1075, 750, 1185, 782]},
            content="b = 4 cm",
            visual_properties={
                "fill_color": [15, 23, 42, 235],
                "stroke_color": [245, 158, 11, 245],
                "text_color": [253, 224, 71, 255],
                "stroke_width": 2,
            },
            pedagogical_role=PedagogicalRole.GIVEN_DATA,
        )
    )

    # 5. Hypotenuse Target Callout (Label event)
    plan["events"].append(
        create_annotation_event(
            event_id="evt_hyp_x",
            event_type=AnnotationEventType.LABEL,
            start_time=12.88,
            end_time=37.71,
            coordinates={"rect": [1225, 455, 1385, 488]},
            content="Hypotenuse = x",
            visual_properties={
                "fill_color": [15, 23, 42, 235],
                "stroke_color": [6, 182, 212, 245],
                "text_color": [103, 232, 249, 255],
                "stroke_width": 2,
            },
            pedagogical_role=PedagogicalRole.QUESTION_PROMPT,
        )
    )

    # 6. Step 1 Equation: x² = 3² + 4² (Equation event)
    plan["events"].append(
        create_annotation_event(
            event_id="evt_step_1",
            event_type=AnnotationEventType.EQUATION,
            start_time=15.92,
            end_time=37.71,
            coordinates={"card_rect": [905, 242, 1515, 404]},
            content={"step_number": 1, "equation": "x² = 3² + 4²", "note": "Pythagoras Theorem"},
            visual_properties={"text_color": [248, 250, 252, 255]},
            pedagogical_role=PedagogicalRole.CALCULATION_STEP,
        )
    )

    # 7. Step 2 Equation: 3² = 9, 4² = 16 (Equation event)
    plan["events"].append(
        create_annotation_event(
            event_id="evt_step_2",
            event_type=AnnotationEventType.EQUATION,
            start_time=21.68,
            end_time=37.71,
            coordinates={"card_rect": [905, 242, 1515, 404]},
            content={"step_number": 2, "equation": "3² = 9,  4² = 16"},
            visual_properties={"text_color": [248, 250, 252, 255]},
            pedagogical_role=PedagogicalRole.CALCULATION_STEP,
        )
    )

    # 8. Step 3 Equation: x² = 9 + 16 = 25 (Equation event)
    plan["events"].append(
        create_annotation_event(
            event_id="evt_step_3",
            event_type=AnnotationEventType.EQUATION,
            start_time=25.52,
            end_time=37.71,
            coordinates={"card_rect": [905, 242, 1515, 404]},
            content={"step_number": 3, "equation": "x² = 9 + 16 = 25"},
            visual_properties={"text_color": [248, 250, 252, 255]},
            pedagogical_role=PedagogicalRole.CALCULATION_STEP,
        )
    )

    # 9. Step 4 Equation: x = √25 = 5 cm (Equation event)
    plan["events"].append(
        create_annotation_event(
            event_id="evt_step_4",
            event_type=AnnotationEventType.EQUATION,
            start_time=30.16,
            end_time=37.71,
            coordinates={"card_rect": [905, 242, 1515, 404]},
            content={"step_number": 4, "equation": "x = √25 = 5 cm"},
            visual_properties={"text_color": [52, 211, 153, 255]},
            pedagogical_role=PedagogicalRole.CALCULATION_STEP,
        )
    )

    # 10. Final Answer Badge (Text/Step Explanation event)
    plan["events"].append(
        create_annotation_event(
            event_id="evt_final_ans",
            event_type=AnnotationEventType.TEXT,
            start_time=34.32,
            end_time=37.71,
            coordinates={"rect": [925, 355, 1495, 395]},
            content="FINAL ANSWER: x = 5 cm (Hypotenuse Length)",
            visual_properties={
                "fill_color": [6, 78, 59, 250],
                "stroke_color": [52, 211, 153, 255],
                "text_color": [236, 253, 245, 255],
                "stroke_width": 2,
            },
            pedagogical_role=PedagogicalRole.FINAL_ANSWER,
        )
    )

    return plan


def save_annotation_plan(plan: Dict[str, Any], filepath: Union[Path, str]) -> Path:
    """Validate and write an annotation plan to disk as JSON."""
    is_valid, errors = validate_annotation_plan(plan)
    if not is_valid:
        raise ValueError(f"Cannot save invalid annotation plan:\n" + "\n".join(errors))

    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)
    return out_path


def load_annotation_plan(filepath: Union[Path, str]) -> Dict[str, Any]:
    """Read an annotation plan from disk and validate it."""
    in_path = Path(filepath)
    if not in_path.exists():
        raise FileNotFoundError(f"Annotation plan not found at: {in_path}")

    with open(in_path, "r", encoding="utf-8") as f:
        plan = json.load(f)

    is_valid, errors = validate_annotation_plan(plan)
    if not is_valid:
        raise ValueError(f"Loaded annotation plan failed validation:\n" + "\n".join(errors))

    return plan
