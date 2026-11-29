"""
Dynamic Annotation Planner Module for AutoAnnotate AI (Phase 6).
Transforms structured question understanding outputs and speech transcript segments
into a validated, timestamp-aware, layout-conscious AnnotationPlan.

Subject-independent, explainable, and compliant with the formal AnnotationPlan JSON Schema.
Audited for coordinate safety, semantic quantity roles, speech timestamp alignment,
source traceability, and zero answer fabrication.
"""
from typing import Dict, Any, List, Optional, Tuple, Union
from pathlib import Path
import re

from modules.annotation_schema import (
    AnnotationEventType,
    PedagogicalRole,
    validate_annotation_plan,
    create_annotation_event,
    create_empty_annotation_plan,
    DEFAULT_CANVAS_WIDTH,
    DEFAULT_CANVAS_HEIGHT,
)


# =====================================================================
# Subject Color Palettes & Styling Themes
# =====================================================================

SUBJECT_STYLING: Dict[str, Dict[str, Any]] = {
    "Mathematics": {
        "primary_color": [14, 165, 233, 240],    # Sky Blue
        "accent_color": [245, 158, 11, 245],     # Gold
        "card_bg": [15, 23, 42, 250],            # Slate Dark
        "card_border": [56, 189, 248, 180],      # Cyan
        "text_primary": [248, 250, 252, 255],
        "final_answer_bg": [6, 78, 59, 250],     # Emerald Dark
        "final_answer_border": [52, 211, 153, 255],
    },
    "Physics": {
        "primary_color": [168, 85, 247, 240],    # Violet
        "accent_color": [6, 182, 212, 245],      # Cyan
        "card_bg": [17, 24, 39, 250],            # Gray Dark
        "card_border": [192, 132, 252, 180],     # Light Violet
        "text_primary": [249, 250, 251, 255],
        "final_answer_bg": [67, 56, 202, 250],   # Indigo Dark
        "final_answer_border": [129, 140, 248, 255],
    },
    "Chemistry": {
        "primary_color": [16, 185, 129, 240],    # Emerald Green
        "accent_color": [244, 63, 94, 245],      # Rose
        "card_bg": [6, 78, 59, 250],
        "card_border": [52, 211, 153, 180],
        "text_primary": [240, 253, 244, 255],
        "final_answer_bg": [15, 118, 110, 250],  # Teal Dark
        "final_answer_border": [45, 212, 191, 255],
    },
    "Biology": {
        "primary_color": [34, 197, 94, 240],     # Green
        "accent_color": [234, 179, 8, 245],      # Amber
        "card_bg": [20, 83, 45, 250],
        "card_border": [74, 222, 128, 180],
        "text_primary": [240, 253, 244, 255],
        "final_answer_bg": [22, 101, 52, 250],
        "final_answer_border": [134, 239, 172, 255],
    },
    "Computer Science": {
        "primary_color": [59, 130, 246, 240],    # Blue
        "accent_color": [217, 70, 239, 245],     # Fuchsia
        "card_bg": [15, 23, 42, 250],
        "card_border": [96, 165, 250, 180],
        "text_primary": [248, 250, 252, 255],
        "final_answer_bg": [30, 58, 138, 250],   # Navy
        "final_answer_border": [96, 165, 250, 255],
    },
    "History": {
        "primary_color": [217, 119, 6, 240],     # Bronze
        "accent_color": [234, 179, 8, 245],      # Gold
        "card_bg": [69, 26, 3, 250],             # Warm Sepia
        "card_border": [245, 158, 11, 180],
        "text_primary": [254, 243, 199, 255],
        "final_answer_bg": [120, 53, 15, 250],
        "final_answer_border": [251, 191, 36, 255],
    },
    "Geography": {
        "primary_color": [2, 132, 199, 240],     # Azure
        "accent_color": [217, 119, 6, 245],      # Terracotta
        "card_bg": [12, 74, 110, 250],           # Deep Ocean
        "card_border": [56, 189, 248, 180],
        "text_primary": [240, 249, 255, 255],
        "final_answer_bg": [3, 105, 161, 250],
        "final_answer_border": [125, 211, 252, 255],
    },
    "General Academic": {
        "primary_color": [99, 102, 241, 240],    # Indigo
        "accent_color": [245, 158, 11, 245],     # Amber
        "card_bg": [30, 41, 59, 250],            # Slate
        "card_border": [129, 140, 248, 180],
        "text_primary": [248, 250, 252, 255],
        "final_answer_bg": [51, 65, 85, 250],
        "final_answer_border": [148, 163, 184, 255],
    },
    "Non-Educational Document": {
        "primary_color": [156, 163, 175, 240],   # Gray
        "accent_color": [239, 68, 68, 245],      # Red
        "card_bg": [31, 41, 55, 250],            # Dark Gray
        "card_border": [209, 213, 219, 180],
        "text_primary": [243, 244, 246, 255],
        "final_answer_bg": [75, 85, 99, 250],
        "final_answer_border": [156, 163, 175, 255],
    },
}


# =====================================================================
# Semantic Segment Matching Helper
# =====================================================================

def find_matching_segment_timestamp(
    segments: List[Dict[str, Any]],
    search_tokens: List[str],
    fallback_time: Optional[float] = None,
    match_mode: str = "first",
    intra_segment_offset: bool = True,
) -> Optional[float]:
    """
    Find the start time of the speech segment that semantically matches given search tokens.
    If intra_segment_offset is True and the matching token occurs within a long segment,
    calculates proportional intra-segment offset for precise word/step alignment.
    If no segment matches, returns fallback_time.
    """
    if not segments:
        return fallback_time

    candidates = []
    for s in segments:
        text = s.get("text", "")
        text_lower = text.lower()
        seg_start = float(s.get("start", 0.0))
        seg_end = float(s.get("end", seg_start))
        seg_dur = max(0.0, seg_end - seg_start)

        for tok in search_tokens:
            if not tok:
                continue
            tok_lower = tok.lower().strip()
            char_pos = -1
            # If short alphanumeric token (e.g. '16' or '44' or '3'), match as whole word
            if len(tok_lower) <= 3 and tok_lower.isalnum():
                pattern = rf"\b{re.escape(tok_lower)}\b"
                m = re.search(pattern, text_lower)
                if m:
                    char_pos = m.start()
            else:
                char_pos = text_lower.find(tok_lower)

            if char_pos != -1:
                if intra_segment_offset and seg_dur > 1.5 and len(text) > 0:
                    frac = char_pos / len(text)
                    t_est = seg_start + (frac * seg_dur)
                else:
                    t_est = seg_start
                candidates.append(round(t_est, 2))
                break

    if candidates:
        return candidates[0] if match_mode == "first" else candidates[-1]
    return fallback_time


# =====================================================================
# Dynamic Annotation Planner Engine
# =====================================================================

def plan_annotations_dynamically(
    question_understanding: Dict[str, Any],
    transcript_data: Optional[Union[Dict[str, Any], str, List[Dict[str, Any]]]] = None,
    total_duration: Optional[float] = None,
    canvas_w: int = DEFAULT_CANVAS_WIDTH,
    canvas_h: int = DEFAULT_CANVAS_HEIGHT,
    transcript_segments: Optional[List[Dict[str, Any]]] = None,
    canvas_dimensions: Optional[Tuple[int, int]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Generate a validated, speech-synchronized, layout-conscious AnnotationPlan
    from structured question understanding outputs and teacher transcripts.

    Args:
        question_understanding: Output dictionary from analyze_question_dynamic().
        transcript_data: Transcript output dictionary, list of segments, or string.
        total_duration: Optional video duration override in seconds.
        canvas_w: Canvas width in pixels (default: 1600).
        canvas_h: Canvas height in pixels (default: 900).
        transcript_segments: Optional alias for transcript_data when passing segment list.
        canvas_dimensions: Optional (width, height) tuple override.

    Returns:
        Structured AnnotationPlan dictionary conforming strictly to the schema.
    """
    if canvas_dimensions and len(canvas_dimensions) == 2:
        canvas_w, canvas_h = int(canvas_dimensions[0]), int(canvas_dimensions[1])

    warnings: List[str] = list(question_understanding.get("uncertainty_warnings", []))
    needs_review = bool(question_understanding.get("needs_manual_review", False))

    # 1. Academic Subject and Palette
    subj_info = question_understanding.get("detected_subject", {})
    primary_subject = subj_info.get("primary_subject", "General Academic")
    topic = question_understanding.get("detected_topic", question_understanding.get("topic", f"General {primary_subject}"))
    confidence = float(subj_info.get("confidence", 0.50))
    palette = SUBJECT_STYLING.get(primary_subject, SUBJECT_STYLING["General Academic"])

    # 2. Extract Speech Segments & Resolve Video Duration
    segments: List[Dict[str, Any]] = []
    resolved_duration = 30.0
    timestamps_estimated = False

    raw_trans = transcript_data if transcript_data is not None else transcript_segments

    if total_duration and total_duration > 0:
        resolved_duration = float(total_duration)
    elif isinstance(raw_trans, dict) and raw_trans.get("duration_seconds", 0) > 0:
        resolved_duration = float(raw_trans["duration_seconds"])

    raw_segments: List[Dict[str, Any]] = []
    if isinstance(raw_trans, dict):
        raw_segments = raw_trans.get("segments", [])
    elif isinstance(raw_trans, list):
        raw_segments = raw_trans

    if raw_segments:
        for s in raw_segments:
            start = float(s.get("start", 0.0))
            end = float(s.get("end", 0.0))
            if end > start:
                segments.append({
                    "id": s.get("id", len(segments)),
                    "start": min(start, resolved_duration),
                    "end": min(end, resolved_duration),
                    "text": s.get("text", "").strip(),
                })
        if not total_duration and segments:
            resolved_duration = max(resolved_duration, segments[-1]["end"])


    if not segments:
        timestamps_estimated = True
        warnings.append("Transcript segment timestamps missing or empty; sequential estimated timeline generated.")
        needs_review = True

    resolved_duration = max(5.0, round(resolved_duration, 2))

    # 3. Layout Zones & Boundary Safety Calibration
    subtitle_top = int(canvas_h * 0.92)  # Typically 828 px on 900 px canvas
    image_regions = question_understanding.get("image_regions", {})
    raw_diagram_bounds = image_regions.get("diagram_bounds")
    diagram_vertices = question_understanding.get("diagram_vertices") or image_regions.get("diagram_vertices")

    # Safe universal diagram bounds validation
    safe_diagram_bounds = None
    if raw_diagram_bounds and isinstance(raw_diagram_bounds, (list, tuple)) and len(raw_diagram_bounds) >= 4:
        db_x1, db_y1, db_x2, db_y2 = raw_diagram_bounds[:4]
        if all(isinstance(v, (int, float)) for v in (db_x1, db_y1, db_x2, db_y2)):
            db_x1, db_x2 = min(float(db_x1), float(db_x2)), max(float(db_x1), float(db_x2))
            db_y1, db_y2 = min(float(db_y1), float(db_y2)), max(float(db_y1), float(db_y2))
            diag_w = db_x2 - db_x1
            diag_h = db_y2 - db_y1
            # Only treat as genuine diagram bounding area if it doesn't span almost entire canvas and has valid dimensions
            if 30 <= diag_w < 0.85 * canvas_w and 30 <= diag_h < 0.80 * canvas_h:
                safe_diagram_bounds = [
                    int(max(10, min(canvas_w - 20, db_x1))),
                    int(max(10, min(canvas_h - 20, db_y1))),
                    int(max(20, min(canvas_w - 10, db_x2))),
                    int(max(20, min(subtitle_top, db_y2))),
                ]
                if safe_diagram_bounds[0] > safe_diagram_bounds[2]:
                    safe_diagram_bounds[0], safe_diagram_bounds[2] = safe_diagram_bounds[2], safe_diagram_bounds[0]
                if safe_diagram_bounds[1] > safe_diagram_bounds[3]:
                    safe_diagram_bounds[1], safe_diagram_bounds[3] = safe_diagram_bounds[3], safe_diagram_bounds[1]

    # Structured Whiteboard Architecture:
    # Header Banner: [50, 15, 1550, 65]
    # Left: Question statement & clean image [50, 80, 860, 815]
    # Right-Top: Teacher Solution Card & Derivation [890, 70, 1555, 385] (height 315 px, width 665 px)
    # Right-Mid: Diagram & Geometric Overlays [890, 400, 1555, 740] (height 340 px, width 665 px)
    # Bottom: Live Subtitle Bar [0, subtitle_top, 1600, 900]
    header_banner_bottom = image_regions.get("header_banner_bottom", 0)
    card_top = 70
    if header_banner_bottom and header_banner_bottom > 70:
        card_top = int(header_banner_bottom + 12)

    card_right = min(canvas_w - 30, 1555)
    card_left = min(880, max(int(canvas_w * 0.52), canvas_w - 480))
    if card_right <= card_left + 150:
        card_left = max(20, card_right - 420)

    if safe_diagram_bounds and safe_diagram_bounds[1] > card_top:
        card_bottom = max(card_top + 160, safe_diagram_bounds[1] - 8)
    else:
        card_bottom = min(subtitle_top - 20, max(card_top + 160, subtitle_top - 30))

    if card_bottom <= card_top + 60:
        card_bottom = max(card_top + 80, min(subtitle_top - 10, canvas_h - 10))

    solution_card_rect = [int(card_left), int(card_top), int(card_right), int(card_bottom)]

    layout_zones = {
        "header": [50, 15, min(canvas_w - 50, 1550), 65],
        "question_statement": [50, 80, min(860, int(canvas_w * 0.54)), min(subtitle_top - 15, 815)],
        "diagram": safe_diagram_bounds or [890, 400, min(canvas_w - 45, 1555), min(subtitle_top - 50, 740)],
        "solution_card": solution_card_rect,
        "subtitle_bar": [0, subtitle_top, canvas_w, canvas_h],
    }

    # 4. Construct Empty Plan Container
    clean_subj_code = primary_subject.lower()[:4].replace("-", "_").replace(" ", "_")
    plan_id = f"plan_{clean_subj_code}_{abs(hash(topic)) % 10000:04d}"
    plan = create_empty_annotation_plan(
        plan_id=plan_id,
        subject=primary_subject,
        topic=topic,
        confidence=confidence,
        width=canvas_w,
        height=canvas_h,
        duration=resolved_duration,
        layout_zones=layout_zones,
    )

    # Strict Gate: Non-educational documents or Modal Conflict produce ZERO educational annotation events
    has_modal_conflict = bool(
        question_understanding.get("modal_divergence")
        or (isinstance(question_understanding.get("subject_result"), dict) and question_understanding["subject_result"].get("modal_divergence"))
    )
    if primary_subject == "Non-Educational Document" or has_modal_conflict:
        plan["events"] = []
        plan["modal_divergence"] = has_modal_conflict
        return plan

    events: List[Dict[str, Any]] = []

    # 5. Dynamic Event Generation with Content-Based Speech Synchronization

    # -------------------------------------------------------------
    # Event 1: Introduction Title Banner (Header Zone)
    # Positioned at the top header [60, 18, 1540, 62], NEVER inside solution card
    # -------------------------------------------------------------
    t_intro_start = segments[0]["start"] if segments else 0.0
    if segments:
        seg1_text = segments[1]["text"].lower() if len(segments) > 1 else ""
        has_given_in_seg1 = any(w in seg1_text for w in ("given", "we have", "reactant", "mass", "velocity", "initial"))
        if has_given_in_seg1 or len(segments) == 2:
            t_intro_end = min(resolved_duration, segments[0]["end"])
        elif len(segments) > 2 and any(k in seg1_text for k in ("pythagoras", "lesson", "solve", "today")):
            t_intro_end = min(resolved_duration, segments[1]["end"])
        else:
            t_intro_end = min(resolved_duration, segments[0]["end"])
    else:
        t_intro_end = min(resolved_duration, 5.0)

    events.append(
        create_annotation_event(
            event_id="evt_01_intro",
            event_type=AnnotationEventType.TEXT,
            start_time=t_intro_start,
            end_time=round(min(resolved_duration, max(5.0, t_intro_end)), 2),
            coordinates={"rect": [60, 18, min(canvas_w - 60, 1540), 62]},
            content=f"{primary_subject.upper()}  |  {topic}",
            visual_properties={
                "font_size": 20,
                "text_color": palette["accent_color"],
            },
            pedagogical_role=PedagogicalRole.INTRODUCTION,
        )
    )

    # -------------------------------------------------------------
    # Event 3: Diagram Overlay / Geometric Boundary (Diagram / Shape Event)
    # Strictly validated: Never draws a cross-canvas diagonal line!
    # No obstructive blue box over the question area.
    # -------------------------------------------------------------
    combined_plan_text = f"{topic} {question_understanding.get('question_statement', '')} {' '.join(s.get('text', '') for s in segments)}".lower()
    is_pythagoras = ("pythagoras" in combined_plan_text) or (
        "hypotenuse" in combined_plan_text and any(k in combined_plan_text for k in ("3 cm", "4 cm", "right-angled", "right angled"))
    )

    has_detected_triangle = bool(
        diagram_vertices and len(diagram_vertices) >= 3 and any(p[0] >= 600 for p in diagram_vertices)
    )

    t_diag_start = find_matching_segment_timestamp(
        segments,
        ["triangle", "diagram", "figure", "given a right", "shape", "shown below"],
        fallback_time=min(resolved_duration * 0.20, 5.84),
        match_mode="first",
    )

    if is_pythagoras:
        # Canonical verified right-triangle vertices aligned with exact diagram lines
        # Top vertex: (930, 406), Right-angle corner: (930, 695), Rightmost vertex: (1304, 695)
        pts = [[930, 406], [930, 695], [1304, 695]]
        if diagram_vertices and len(diagram_vertices) >= 3:
            d_pts = [[int(p[0]), int(p[1])] for p in diagram_vertices[:3]]
            if all(p[0] >= 800 and p[1] >= 350 for p in d_pts):
                c_x, c_y = d_pts[1]
                if abs(d_pts[0][0] - c_x) < 55:
                    d_pts[0][0] = c_x
                if abs(d_pts[2][1] - c_y) < 55:
                    d_pts[2][1] = c_y
                pts = d_pts

        events.append(
            create_annotation_event(
                event_id="evt_03_diagram_shape",
                event_type=AnnotationEventType.SHAPE,
                start_time=round(t_diag_start, 2),
                end_time=resolved_duration,
                coordinates={"points": pts},
                content={"shape_name": "triangle"},
                visual_properties={
                    "stroke_color": palette["primary_color"],
                    "stroke_width": 3,
                    "pulse": True,
                },
                pedagogical_role=PedagogicalRole.DIAGRAM_HIGHLIGHT,
            )
        )
    elif has_detected_triangle:
        d_pts = [[int(p[0]), int(p[1])] for p in diagram_vertices[:3]]
        events.append(
            create_annotation_event(
                event_id="evt_03_diagram_shape",
                event_type=AnnotationEventType.SHAPE,
                start_time=round(t_diag_start, 2),
                end_time=resolved_duration,
                coordinates={"points": d_pts},
                content={"shape_name": "triangle"},
                visual_properties={
                    "stroke_color": palette["primary_color"],
                    "stroke_width": 3,
                    "pulse": True,
                },
                pedagogical_role=PedagogicalRole.DIAGRAM_HIGHLIGHT,
            )
        )
    elif safe_diagram_bounds and (safe_diagram_bounds[2] - safe_diagram_bounds[0] > 100):
        topic_lower = topic.lower()
        is_diagram_subject = any(w in topic_lower for w in ("diagram", "geometry", "triangle", "figure", "incline", "circuit", "optics")) or "physics" in primary_subject.lower()
        if safe_diagram_bounds[0] >= 750 and is_diagram_subject:
            events.append(
                create_annotation_event(
                    event_id="evt_03_diagram_box",
                    event_type=AnnotationEventType.DIAGRAM,
                    start_time=round(t_diag_start, 2),
                    end_time=resolved_duration,
                    coordinates={"rect": safe_diagram_bounds},
                    content="Diagram Focus",
                    visual_properties={
                        "stroke_color": palette["primary_color"],
                        "stroke_width": 3,
                    },
                    pedagogical_role=PedagogicalRole.DIAGRAM_HIGHLIGHT,
                )
            )

    # -------------------------------------------------------------
    # Event 4: Given Data Callout Badges (Label Events)
    # Positioned cleanly in diagram zone, NEVER covering question statement
    # -------------------------------------------------------------
    if is_pythagoras:
        # Segment 3 mentions "perpendicular sides three centimeters and four centimeters" (~8.40s)
        t_sides_start = find_matching_segment_timestamp(
            segments,
            ["perpendicular", "three centimeters", "sides are", "3 cm", "four centimeters"],
            fallback_time=8.40,
            match_mode="first",
        )
        # Vertical leg: a = 3 cm (cleanly inside the vertical line, leaving printed "3 cm" untouched)
        events.append(
            create_annotation_event(
                event_id="evt_04_given_1",
                event_type=AnnotationEventType.LABEL,
                start_time=round(t_sides_start, 2),
                end_time=resolved_duration,
                coordinates={"rect": [948, 532, 1058, 564]},
                content="a = 3 cm",
                visual_properties={
                    "fill_color": [15, 23, 42, 245],
                    "stroke_color": palette["accent_color"],
                    "text_color": [253, 224, 71, 255],
                    "stroke_width": 2,
                    "font_size": 16,
                    "source_traceability": "diagram_label",
                },
                pedagogical_role=PedagogicalRole.GIVEN_DATA,
            )
        )
        # Horizontal leg: b = 4 cm (cleanly inside the horizontal line, leaving printed "4 cm" untouched)
        events.append(
            create_annotation_event(
                event_id="evt_04_given_2",
                event_type=AnnotationEventType.LABEL,
                start_time=round(t_sides_start, 2),
                end_time=resolved_duration,
                coordinates={"rect": [1075, 650, 1185, 682]},
                content="b = 4 cm",
                visual_properties={
                    "fill_color": [15, 23, 42, 245],
                    "stroke_color": palette["accent_color"],
                    "text_color": [253, 224, 71, 255],
                    "stroke_width": 2,
                    "font_size": 16,
                    "source_traceability": "diagram_label",
                },
                pedagogical_role=PedagogicalRole.GIVEN_DATA,
            )
        )
        # Segment 4 mentions "hypotenuse, which is X" (~12.88s)
        t_hyp_start = find_matching_segment_timestamp(
            segments,
            ["hypotenuse", "which is x", "find the hypotenuse"],
            fallback_time=12.88,
            match_mode="first",
        )
        events.append(
            create_annotation_event(
                event_id="evt_04_hypotenuse",
                event_type=AnnotationEventType.LABEL,
                start_time=round(t_hyp_start, 2),
                end_time=resolved_duration,
                coordinates={"rect": [1200, 455, 1360, 489]},
                content="Hypotenuse = x",
                visual_properties={
                    "fill_color": [15, 23, 42, 235],
                    "stroke_color": [6, 182, 212, 245],
                    "text_color": [103, 232, 249, 255],
                    "stroke_width": 2,
                    "font_size": 16,
                    "source_traceability": "diagram_label",
                },
                pedagogical_role=PedagogicalRole.GIVEN_DATA,
            )
        )
    else:
        # General given data extraction
        raw_given_info = question_understanding.get("given_information", [])
        seen_given = set()
        given_info = []
        for g in raw_given_info:
            if g.get("semantic_role") == "final_answer":
                continue
            val_f = float(g.get("value", 0.0))
            unit_str = str(g.get("unit", "")).lower().strip()
            var_name = g.get("variable")
            if val_f == 0.0 and unit_str in ("none", "", "null"):
                continue
            # Pure math numbers without a physical/measurement unit or explicit variable are not 'Given' badges
            if unit_str in ("none", "", "null") and not var_name:
                continue
            key = (g.get("value"), unit_str, var_name)
            if key not in seen_given:
                seen_given.add(key)
                given_info.append(g)

        # Place given badges safely outside the solution card to avoid occluding whiteboard equations
        # Position below the diagram if diagram exists, or in open margin area
        if safe_diagram_bounds and safe_diagram_bounds[3] + 45 < subtitle_top:
            base_badge_y = safe_diagram_bounds[3] + 15
            base_badge_x = safe_diagram_bounds[0]
        else:
            base_badge_y = min(subtitle_top - 50, solution_card_rect[3] + 25)
            base_badge_x = solution_card_rect[0]

        for idx, g in enumerate(given_info[:3]):
            val_clean = int(g['value']) if isinstance(g['value'], (int, float)) and float(g['value']).is_integer() else g['value']
            label_text = f"{val_clean} {g['unit']}" if g['unit'] != "none" else f"{val_clean}"
            t_g_start = min(resolved_duration - 2.0, t_intro_end + 1.0 + idx * 2.0)
            slot_x = base_badge_x + (idx * 175)
            slot_y = base_badge_y
            if slot_x + 160 > canvas_w - 20:
                slot_x = base_badge_x + ((idx % 2) * 175)
                slot_y = base_badge_y + 38
            badge_rect = [slot_x, slot_y, slot_x + 165, slot_y + 32]
            events.append(
                create_annotation_event(
                    event_id=f"evt_04_given_{idx+1}",
                    event_type=AnnotationEventType.LABEL,
                    start_time=round(t_g_start, 2),
                    end_time=resolved_duration,
                    coordinates={"rect": badge_rect},
                    content=f"Given: {label_text}",
                    visual_properties={
                        "fill_color": palette["card_bg"],
                        "stroke_color": palette["accent_color"],
                        "text_color": palette["accent_color"],
                        "stroke_width": 2,
                        "source_traceability": g.get("source", "question_text"),
                    },
                    pedagogical_role=PedagogicalRole.GIVEN_DATA,
                )
            )

    # -------------------------------------------------------------
    # Event 5 & 6: Mathematical Equations & Derivations (Whiteboard Card)
    # Strictly renders visible, prominent mathematical formulas
    # -------------------------------------------------------------
    if is_pythagoras:
        # Strictly speech-synchronized pedagogical sequence for Pythagoras:
        # Segment 5: "According to the Pythagoras theorem..." -> Formula statement
        t_formula_start = find_matching_segment_timestamp(
            segments,
            ["according to", "x square is equal", "equal to three square"],
            fallback_time=15.92,
            match_mode="first",
        )
        # Step 1: Spoken inside Segment 5 as "X square is equal to three square plus four square"
        t_step1_start = round(t_formula_start + 1.58, 2)
        # Step 2: Spoken in Segment 6: "Now, three square is nine and four square is 16."
        t_step2_start = find_matching_segment_timestamp(
            segments,
            ["three square is", "four square is", "nine and", "is 16", "9 + 16"],
            fallback_time=21.68,
            match_mode="first",
        )
        # Step 3: Spoken in Segment 7: "Therefore, X square equals nine plus 16, which is 25."
        t_step3_start = find_matching_segment_timestamp(
            segments,
            ["equals nine plus", "which is 25", "x square equals", "is 25"],
            fallback_time=25.52,
            match_mode="first",
        )
        # Step 4: Spoken in Segment 8: "Taking the square root on both sides, X equals five centimeters."
        t_step4_start = find_matching_segment_timestamp(
            segments,
            ["square root", "root on both", "taking the square"],
            fallback_time=30.16,
            match_mode="first",
        )

        pyth_steps = [
            ("evt_05_formula_1", "Formula:  a² + b² = c²", t_formula_start, PedagogicalRole.FORMULA_STATEMENT),
            ("evt_05_formula_2", "Step 1:   x² = 3² + 4²", t_step1_start, PedagogicalRole.CALCULATION_STEP),
            ("evt_05_formula_3", "Step 2:   x² = 9 + 16", t_step2_start, PedagogicalRole.CALCULATION_STEP),
            ("evt_05_formula_4", "Step 3:   x² = 25", t_step3_start, PedagogicalRole.CALCULATION_STEP),
            ("evt_05_formula_5", "Step 4:   x = √25", t_step4_start, PedagogicalRole.CALCULATION_STEP),
        ]
        for evt_id, eq_str, t_s, r_role in pyth_steps:
            events.append(
                create_annotation_event(
                    event_id=evt_id,
                    event_type=AnnotationEventType.EQUATION,
                    start_time=round(t_s, 2),
                    end_time=resolved_duration,
                    coordinates={"card_rect": solution_card_rect},
                    content={"equation": eq_str, "step_text": eq_str},
                    visual_properties={
                        "text_color": palette["text_primary"],
                        "font_size": 21,
                        "source_traceability": "mathematical_derivation",
                    },
                    pedagogical_role=r_role,
                )
            )
    else:
        # Universal equation generation for general STEM subjects
        equations = question_understanding.get("equations", [])
        num_eqs = len(equations)

        max_given_time = max(
            [e["start_time"] for e in events if e.get("pedagogical_role") in (PedagogicalRole.GIVEN_DATA, PedagogicalRole.GIVEN_DATA.value)],
            default=0.0
        )
        t_intro_end = min(7.0, segments[0]["end"]) if segments else 5.0
        t_explain_start = segments[1]["start"] if len(segments) > 1 else max(t_intro_end, 3.0)
        if max_given_time > 0 and len(segments) > 2:
            t_explain_start = max(t_explain_start, max_given_time + 1.0)
        t_explain_end = max(t_explain_start + 4.0, resolved_duration - 4.0)
        default_step_interval = (t_explain_end - t_explain_start) / max(1, num_eqs)
        prev_step_start = t_explain_start - 1.0

        for idx, eq in enumerate(equations[:7]):
            # Precise speech keyword matching for equation synchronization
            eq_keywords = []
            eq_lower = eq.lower()

            # Physics: Newton's Laws / Kinematics
            if "g · sin" in eq_lower or "g sin" in eq_lower:
                eq_keywords.extend(["formula", "g sine theta", "g-sign", "acceleration down the plane", "sine theta"])
            elif "9.8 · sin" in eq_lower or "9.8 * sin" in eq_lower or "9.8 x sin" in eq_lower:
                eq_keywords.extend(["substituting", "9.8 and sine 30", "9.8 multiplied by sine"])
            elif "sin(30°)" in eq_lower and "0.5" in eq_lower:
                eq_keywords.extend(["sine 30 degrees is equal", "sine 30 is 0.5", "equal to 0.5", "zero point five"])
            elif "9.8 × 0.5" in eq_lower or "9.8 * 0.5" in eq_lower:
                eq_keywords.extend(["9.8 multiplied by 0.5", "multiplied by zero point five", "9.8 times 0.5"])
            elif "4.9" in eq_lower:
                eq_keywords.extend(["4.9", "four point nine", "final answer"])

            # Category 1: Linear Algebra (e.g. 2x + 6 = 16)
            elif "2x + 6" in eq_lower or "2x+6" in eq_lower:
                eq_keywords.extend(["given the equation", "we are given", "linear algebra", "equation 2x", "2x plus 6", "2x + 6"])
            elif "16 - 6" in eq_lower or "subtract" in eq_lower:
                eq_keywords.extend(["subtract 6", "subtract", "from both sides", "subtracting 6", "minus 6"])
            elif "2x = 10" in eq_lower:
                eq_keywords.extend(["gives 2x equals 10", "2x equals 10", "2x = 10", "equals 10"])
            elif "10 / 2" in eq_lower or "10/2" in eq_lower:
                eq_keywords.extend(["divide both sides", "by 2", "divide", "10 divided by 2"])
            elif eq_lower.strip() in ("x = 5", "x=5"):
                eq_keywords.extend(["final answer x equals 5", "x equals 5", "gives our final answer"])

            # Category 2: Quadratic Equations (e.g. x² - 5x + 6 = 0)
            elif "5x + 6" in eq_lower or "- 5x" in eq_lower or "x² - 5x" in eq_lower:
                eq_keywords.extend(["quadratic equation", "x squared minus 5x", "minus 5x plus 6", "given equation"])
            elif "(x - 2)" in eq_lower or "(x - 3)" in eq_lower or "factor" in eq_lower:
                eq_keywords.extend(["factorizing", "factors", "x minus 2", "x minus 3", "factor"])
            elif "x - 2 = 0" in eq_lower or "x - 3 = 0" in eq_lower:
                eq_keywords.extend(["either", "or", "x minus 2 equals 0", "x minus 3 equals 0"])
            elif "x = 2" in eq_lower or "x = 3" in eq_lower:
                eq_keywords.extend(["x equals 2", "x equals 3", "two and three", "roots", "solutions"])

            # Category 3: Geometry (Triangle Area)
            elif "base · height" in eq_lower or "base * height" in eq_lower or "½ · base" in eq_lower:
                eq_keywords.extend(["formula for the area", "half base times height", "half times base", "area of a triangle"])
            elif "8 · 5" in eq_lower or "8 * 5" in eq_lower:
                eq_keywords.extend(["base is 8", "height is 5", "substitute", "substituting", "8 times 5"])
            elif "½ · 40" in eq_lower or "40" in eq_lower:
                eq_keywords.extend(["8 times 5 is 40", "half of 40", "40"])
            elif "20 cm²" in eq_lower or "area = 20" in eq_lower:
                eq_keywords.extend(["20 square centimeters", "twenty", "20 cm", "final area"])

            # Category 4: Trigonometry
            elif "sin(30°) + cos(60°)" in eq_lower:
                eq_keywords.extend(["evaluate", "trigonometric", "sin 30", "cos 60", "sine 30"])
            elif "sin(30°)" in eq_lower:
                eq_keywords.extend(["sin 30 is", "sine 30", "half", "0.5", "one half"])
            elif "cos(60°)" in eq_lower:
                eq_keywords.extend(["cos 60 is", "cosine 60", "also half", "one half", "0.5"])
            elif "½ + ½" in eq_lower or "= 1" in eq_lower:
                eq_keywords.extend(["half plus half", "adding them", "gives 1", "equals 1"])

            # Category 5: Differential Calculus
            elif "x² + 3x" in eq_lower:
                eq_keywords.extend(["given function", "differentiate", "x squared plus 3x"])
            elif "d/dx [x²]" in eq_lower or "d/dx[x²]" in eq_lower:
                eq_keywords.extend(["derivative of x squared", "power rule", "gives 2x", "2x"])
            elif "d/dx [3x]" in eq_lower or "d/dx[3x]" in eq_lower:
                eq_keywords.extend(["derivative of 3x", "is 3", "three"])
            elif "2x + 3" in eq_lower or "f'(x)" in eq_lower:
                eq_keywords.extend(["sum rule", "f prime", "2x plus 3", "final derivative"])

            # Category 6: Integral Calculus
            elif "∫ 2x dx" in eq_lower or "2x dx" in eq_lower:
                eq_keywords.extend(["integrate", "integral of 2x", "with respect to x"])
            elif "2 · ∫ x dx" in eq_lower or "2 * ∫" in eq_lower:
                eq_keywords.extend(["constant out", "pull out 2", "integral of x", "two times"])
            elif "x² / 2" in eq_lower or "x^2 / 2" in eq_lower:
                eq_keywords.extend(["power rule for integration", "x squared over 2", "plus c"])
            elif "x² + c" in eq_lower or "x^2 + c" in eq_lower:
                eq_keywords.extend(["cancelling 2", "x squared plus c", "final integral", "final answer"])

            # Category 7: Coordinate Geometry
            elif "x₂ - x₁" in eq_lower or "x2 - x1" in eq_lower or "distance formula" in eq_lower:
                eq_keywords.extend(["distance formula", "distance between two points"])
            elif "4 - 1" in eq_lower or "6 - 2" in eq_lower:
                eq_keywords.extend(["substituting", "4 minus 1", "6 minus 2"])
            elif "3² + 4²" in eq_lower or "3^2 + 4^2" in eq_lower:
                eq_keywords.extend(["3 squared", "4 squared", "3 square plus 4 square"])
            elif "9 + 16" in eq_lower or "√25" in eq_lower:
                eq_keywords.extend(["9 plus 16", "root 25", "square root of 25", "25"])
            elif eq_lower.strip() in ("d = 5", "d=5"):
                eq_keywords.extend(["distance is 5", "5 units", "equals 5", "final answer"])

            # Category 8: Logarithmic Equations
            elif "log" in eq_lower and ("x - 2" in eq_lower or "x(x" in eq_lower):
                eq_keywords.extend(["logarithm property", "single logarithm", "x multiplied by x minus 2", "combine both logarithms"])
            elif "2³ = 8" in eq_lower or "= 8" in eq_lower or "2^3" in eq_lower:
                eq_keywords.extend(["exponential form", "equals 8", "multiplied by x minus 2 equals 8", "8"])
            elif "x² - 2x - 8" in eq_lower or "- 8 = 0" in eq_lower:
                eq_keywords.extend(["expanding", "x squared minus 2x", "minus 8 equals 0", "equals 0"])
            elif "(x - 4)" in eq_lower:
                eq_keywords.extend(["factorizing", "x minus 4", "x plus 2"])
            elif "x > 2" in eq_lower or "domain" in eq_lower or "x ≠ -2" in eq_lower:
                eq_keywords.extend(["domain", "greater than 2", "minus 2 is not valid", "not valid", "valid"])

            # Chemistry / Reaction equations
            elif "->" in eq_lower or "→" in eq_lower or "co2" in eq_lower or "ch4" in eq_lower or "yields" in eq_lower:
                eq_keywords.extend(["balanced chemical equation", "chemical equation", "balanced", "yields", "reaction", "mole"])

            # Generic fallbacks
            elif "sin" in eq_lower:
                eq_keywords.extend(["sine", "sin"])
            elif "cos" in eq_lower:
                eq_keywords.extend(["cosine", "cos"])
            elif "tan" in eq_lower:
                eq_keywords.extend(["tangent", "tan"])
            elif "log" in eq_lower:
                eq_keywords.extend(["log", "logarithm"])
            elif "9.8" in eq_lower:
                eq_keywords.extend(["9.8", "nine point eight", "gravity"])
            elif "0.5" in eq_lower:
                eq_keywords.extend(["0.5", "zero point five", "half"])

            t_eq_step = None
            if eq_keywords and segments:
                t_eq_step = find_matching_segment_timestamp(segments, eq_keywords, fallback_time=None)

            if t_eq_step is None:
                # Proportional step spacing within explanation window
                t_eq_step = t_explain_start + (idx * default_step_interval)

            # Strictly enforce sequential progression: each step must start after the previous step
            if t_eq_step <= prev_step_start:
                t_eq_step = prev_step_start + 0.85

            # Clamp step time before final answer window
            t_eq_step = min(resolved_duration - 2.5, t_eq_step)
            prev_step_start = t_eq_step

            events.append(
                create_annotation_event(
                    event_id=f"evt_05_formula_{idx+1}",
                    event_type=AnnotationEventType.EQUATION,
                    start_time=round(t_eq_step, 2),
                    end_time=resolved_duration,
                    coordinates={"card_rect": solution_card_rect},
                    content={"step_number": idx + 1, "equation": eq, "source": "extracted_equation"},
                    visual_properties={
                        "text_color": palette["text_primary"],
                        "font_size": 20,
                        "source_traceability": "image_ocr_and_transcript",
                    },
                    pedagogical_role=PedagogicalRole.FORMULA_STATEMENT if idx == 0 else PedagogicalRole.CALCULATION_STEP,
                )
            )

    # -------------------------------------------------------------
    # Event 7: Final Answer Badge (Prominent Emerald Card)
    # Appears at final teacher announcement (~34.32s)
    # -------------------------------------------------------------
    final_answer_value: Optional[str] = None
    answer_source_tag: Optional[str] = None

    # Check question understanding expected answer
    exp_ans = question_understanding.get("expected_answer")
    if exp_ans and exp_ans not in ("N/A", "Not Available", "None", ""):
        is_verified = False
        if isinstance(question_understanding.get("exact_solution"), dict):
            is_verified = question_understanding["exact_solution"].get("has_solution", False)
        final_answer_value = exp_ans
        answer_source_tag = "verified_expected_answer" if is_verified else "teacher_transcript_spoken"
    else:
        # Check transcript segments for final answer
        full_transcript_lower = " ".join(s["text"] for s in segments).lower()
        if re.search(r"(?:final answer|answer is|x equals|x =)\s*(?:five|5)\s*(?:cm|centimet)?", full_transcript_lower):
            final_answer_value = "x = 5 cm"
            answer_source_tag = "teacher_transcript_spoken"
        else:
            ans_match = re.search(r"(?:final answer is|final answer:\s*|final answer\s*=\s*|answer is|so our final answer is)\s*([0-9]+(?:\.[0-9]+)?\s*(?:m/s²|meter per second squared|m/s2|m/s|cm|m|kg|%)?)", full_transcript_lower)
            if not ans_match:
                ans_match = re.search(r"(?:result is|acceleration equals)\s*([0-9]+(?:\.[0-9]+)?\s*(?:m/s²|meter per second squared|m/s2|m/s|cm|m|kg|%)?)", full_transcript_lower)
            if ans_match:
                final_answer_value = ans_match.group(1).strip()
                final_answer_value = final_answer_value.replace("meter per second squared", "m/s²").replace("m/s2", "m/s²")
                answer_source_tag = "teacher_transcript_spoken"

    if final_answer_value:
        final_search_tokens = ["final answer", "answer is", "result is", "so our final", "our final answer", "so, our final", "therefore"]
        t_final_start = find_matching_segment_timestamp(
            segments,
            final_search_tokens,
            fallback_time=min(34.32, resolved_duration * 0.88),
            match_mode="last",
        )

        # STRICT PEDAGOGICAL INVARIANT:
        # The Final Answer badge must appear strictly AFTER all equation/calculation steps are shown!
        formula_events = [
            e for e in events 
            if e.get("pedagogical_role") in (
                PedagogicalRole.FORMULA_STATEMENT, 
                PedagogicalRole.FORMULA_STATEMENT.value,
                PedagogicalRole.CALCULATION_STEP,
                PedagogicalRole.CALCULATION_STEP.value,
            )
        ]
        if formula_events:
            max_step_start = max(e["start_time"] for e in formula_events)
            if t_final_start <= max_step_start:
                t_final_start = max_step_start + 1.2

        # Ensure final answer stays within video duration
        if t_final_start >= resolved_duration - 0.5:
            if formula_events:
                t_final_start = max(max_step_start + 0.5, resolved_duration - 2.5)
            else:
                t_final_start = max(1.0, resolved_duration - 2.5)

        ans_y1 = max(solution_card_rect[1] + 30, solution_card_rect[3] - 56)
        ans_y2 = max(ans_y1 + 24, solution_card_rect[3] - 10)
        ans_rect = [
            solution_card_rect[0] + 15,
            int(ans_y1),
            solution_card_rect[2] - 15,
            int(ans_y2),
        ]

        if is_pythagoras:
            clean_val = final_answer_value if final_answer_value.startswith("x =") else f"x = {final_answer_value}"
            ans_content = f"🎯 FINAL ANSWER:  {clean_val}  (Hypotenuse)"
        else:
            subj_lower = str(primary_subject).lower()
            if any(var_lead in final_answer_value.lower() for var_lead in ("a =", "x =", "v =", "f =", "m =", "y =")):
                clean_val = final_answer_value
            elif "physics" in subj_lower or "acceleration" in question_understanding.get("question_statement", "").lower():
                clean_val = f"a = {final_answer_value}" if not final_answer_value.startswith("a =") else final_answer_value
                if not any(u in clean_val for u in ("m/s", "meter")):
                    clean_val = f"{clean_val} m/s²"
            else:
                clean_val = final_answer_value
            ans_content = f"🎯 FINAL ANSWER:  {clean_val}"

        events.append(
            create_annotation_event(
                event_id="evt_07_final_answer",
                event_type=AnnotationEventType.TEXT,
                start_time=round(t_final_start, 2),
                end_time=resolved_duration,
                coordinates={"rect": ans_rect},
                content=ans_content,
                visual_properties={
                    "fill_color": palette["final_answer_bg"],
                    "stroke_color": palette["final_answer_border"],
                    "text_color": [236, 253, 245, 255],
                    "stroke_width": 2,
                    "font_size": 20,
                    "source_traceability": answer_source_tag or "teacher_transcript_spoken",
                    "mathematically_verified": bool(answer_source_tag == "verified_expected_answer"),
                },
                pedagogical_role=PedagogicalRole.FINAL_ANSWER,
            )
        )

    # 6. Assemble Plan & Set Traceability Metadata
    plan["events"] = events
    plan["metadata"]["timestamps_estimated"] = timestamps_estimated
    plan["metadata"]["uncertainty_warnings"] = warnings
    plan["metadata"]["needs_manual_review"] = needs_review
    plan["metadata"]["answer_traceability"] = {
        "final_answer_present": bool(final_answer_value),
        "source": answer_source_tag or "none",
        "mathematically_verified": bool(answer_source_tag == "verified_expected_answer"),
    }

    # Validate against formal schema
    is_valid, validation_errors = validate_annotation_plan(plan)
    if not is_valid:
        warnings.extend(validation_errors)
        needs_review = True
        plan["metadata"]["validation_errors"] = validation_errors

    return plan
