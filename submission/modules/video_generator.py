"""
Automated Annotation Video Synthesis Pipeline for AutoAnnotate AI.
Generates 24 FPS video frames synchronizing teacher speech with dynamic visual whiteboard annotations,
highlights, arrows, and step-by-step mathematical calculations, muxed with audio into an MP4 via FFmpeg.
"""
import os
import json
import math
import time
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Callable, Union
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from modules.constants import OUTPUTS_DIR
from modules.annotation_schema import AnnotationEventType, PedagogicalRole
from modules.dynamic_annotation_planner import SUBJECT_STYLING



def get_available_font(size: int = 22, bold: bool = False) -> ImageFont.ImageFont:
    """Load a crisp system font (macOS or Linux) or fall back to default."""
    font_candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in font_candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def get_audio_duration_seconds(audio_path: str | Path) -> float:
    """Query exact audio duration in seconds using ffprobe or wave fallback."""
    audio_path = str(audio_path)
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            audio_path,
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode("utf-8").strip()
        dur = float(out)
        if dur > 0:
            return dur
    except Exception:
        pass

    # Fallback to wave module if WAV format
    if audio_path.lower().endswith(".wav"):
        try:
            import wave
            with wave.open(audio_path, "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                return frames / float(rate)
        except Exception:
            pass

    return 37.71  # Default sample audio duration fallback


def build_annotation_timeline(
    transcript_data: Dict[str, Any],
    question_analysis: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Construct a chronological sequence of visual annotation events synchronized with speech.

    Args:
        transcript_data: Phase 2 transcript JSON with segment timestamps.
        question_analysis: Phase 3 question analysis JSON.

    Returns:
        List of chronological timeline event dictionaries.
    """
    segments = transcript_data.get("segments", [])

    # Default calibrated timestamps based on teacher audio if segments are empty
    # Segments in explanation.wav:
    # 0: [0.00 -> 1.36] "Hello students."
    # 1: [1.36 -> 5.84] "Today we are going to solve a question based on the Pythagoras theorem."
    # 2: [5.84 -> 8.40] "We are given a right-angled triangle."
    # 3: [8.40 -> 12.88] "The two perpendicular sides are three centimeters and four centimeters."
    # 4: [12.88 -> 15.92] "We need to find the hypotenuse, which is X."
    # 5: [15.92 -> 21.68] "According to the Pythagoras theorem, X square is equal to three square plus four square."
    # 6: [21.68 -> 25.52] "Now, three square is nine and four square is 16."
    # 7: [25.52 -> 30.16] "Therefore, X square equals nine plus 16, which is 25."
    # 8: [30.16 -> 34.32] "Taking the square root on both sides, X equals five centimeters."
    # 9: [34.32 -> 38.32] "So, our final answer is five centimeters."

    timeline = []
    for seg in segments:
        text = seg.get("text", "")
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        timeline.append({
            "id": seg.get("id", 0),
            "start": start,
            "end": end,
            "text": text,
        })

    return timeline


def to_rgba(
    color: Any,
    default: Any = (255, 255, 255, 255),
    alpha_override: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """Convert hex string, RGB, or RGBA list/tuple into a clamped RGBA 4-tuple."""
    target = color if color is not None else default
    if target is None:
        return (255, 255, 255, 255)
    if isinstance(target, str):
        c = target.strip()
        if c.startswith("#"):
            c = c.lstrip("#")
            if len(c) == 6:
                r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
                a = alpha_override if alpha_override is not None else 255
                return (r, g, b, a)
            elif len(c) == 8:
                r, g, b, a = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), int(c[6:8], 16)
                if alpha_override is not None:
                    a = alpha_override
                return (r, g, b, a)
        return (255, 255, 255, 255)
    if isinstance(target, (list, tuple)):
        if len(target) >= 4:
            a = alpha_override if alpha_override is not None else int(target[3])
            return (
                max(0, min(255, int(target[0]))),
                max(0, min(255, int(target[1]))),
                max(0, min(255, int(target[2]))),
                max(0, min(255, int(a))),
            )
        elif len(target) == 3:
            a = alpha_override if alpha_override is not None else 255
            return (
                max(0, min(255, int(target[0]))),
                max(0, min(255, int(target[1]))),
                max(0, min(255, int(target[2]))),
                max(0, min(255, int(a))),
            )
    return (255, 255, 255, 255)


def safe_clamp_rect(
    rect: List[int | float],
    canvas_w: int = 1600,
    canvas_h: int = 900,
    max_y: Optional[int] = None,
) -> List[int]:
    """Clamp a [x1, y1, x2, y2] bounding box within canvas dimensions and above subtitle bar."""
    if not isinstance(rect, (list, tuple)) or len(rect) < 4:
        return [10, 10, 100, 50]
    limit_y = max_y if max_y is not None else canvas_h
    x1 = max(0, min(int(rect[0]), canvas_w - 2))
    y1 = max(0, min(int(rect[1]), limit_y - 2))
    x2 = max(x1 + 2, min(int(rect[2]), canvas_w))
    y2 = max(y1 + 2, min(int(rect[3]), limit_y))
    return [x1, y1, x2, y2]


def validate_and_sanitize_points(
    points: List[Any],
    canvas_w: int = 1600,
    canvas_h: int = 900,
    max_safe_y: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """
    Validate, sanitize, and normalize a list of 2D points.
    Converts normalized coordinates (<= 1.0) to pixel coordinates.
    Clamps within canvas dimensions.
    Rejects geometry that creates cross-canvas diagonal lines (dx > 0.42*W and dy > 0.42*H).
    """
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        return []

    limit_y = max_safe_y if max_safe_y is not None else canvas_h
    sanitized: List[Tuple[int, int]] = []

    for pt in points:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        try:
            x, y = float(pt[0]), float(pt[1])
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                x = x * canvas_w
                y = y * canvas_h
            cx = max(0, min(int(x), canvas_w - 2))
            cy = max(0, min(int(y), limit_y - 2))
            sanitized.append((cx, cy))
        except (ValueError, TypeError):
            continue

    if len(sanitized) < 2:
        return []

    # Check for invalid cross-canvas diagonal edges:
    # A diagonal connecting across both halves of the canvas indicates an invalid bounding-box cross.
    n = len(sanitized)
    for i in range(n):
        p1 = sanitized[i]
        p2 = sanitized[(i + 1) % n] if n > 2 else sanitized[1]
        dx = abs(p2[0] - p1[0])
        dy = abs(p2[1] - p1[1])
        if dx > 0.42 * canvas_w and dy > 0.42 * canvas_h:
            # Cross-canvas diagonal detected! Reject invalid cross-screen geometry
            return []

    return sanitized


def draw_dynamic_event(
    draw: ImageDraw.ImageDraw,
    event: Dict[str, Any],
    current_time: float,
    fonts: Dict[str, ImageFont.ImageFont],
    canvas_w: int = 1600,
    canvas_h: int = 900,
    palette: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Render a single validated annotation event on the PIL drawing canvas.
    Supports all 10 schema event types with layout-safe boundaries and subject styling.
    """
    event_type = str(event.get("type", "")).lower()
    coords = event.get("coordinates", {})
    content = event.get("content", "")
    props = event.get("visual_properties", {})
    role = str(event.get("pedagogical_role", "")).lower()
    pal = palette or SUBJECT_STYLING.get("General Academic", {})
    max_safe_y = int(canvas_h * 0.92)  # Avoid colliding with bottom subtitle bar

    # 1. HIGHLIGHT EVENT
    if event_type == AnnotationEventType.HIGHLIGHT.value:
        region = coords.get("target_region") or coords.get("rect") or [50, 80, 860, 815]
        rect = safe_clamp_rect(region, canvas_w, canvas_h, max_y=max_safe_y)
        # Never draw large obstructive tinted washes over the question card
        if (rect[2] - rect[0]) > 350 and (rect[3] - rect[1]) > 250:
            return
        stroke_col = to_rgba(props.get("stroke_color"), pal.get("primary_color", (14, 165, 233, 240)))
        opacity = float(props.get("opacity", 0.18))
        fill_col = to_rgba(props.get("fill_color"), stroke_col, alpha_override=int(255 * opacity))
        stroke_w = int(props.get("stroke_width", 2))
        draw.rounded_rectangle(rect, radius=6, fill=fill_col, outline=stroke_col, width=stroke_w)
        if content and str(content) not in ("Problem Statement", ""):
            txt = str(content)[:45]
            pill_w = min(len(txt) * 9 + 14, rect[2] - rect[0] - 10)
            draw.rounded_rectangle([rect[0] + 6, rect[1] + 6, rect[0] + 6 + pill_w, rect[1] + 28], radius=4, fill=(15, 23, 42, 220), outline=stroke_col, width=1)
            draw.text((rect[0] + 12, rect[1] + 8), txt, fill=stroke_col, font=fonts.get("badge", fonts["small_bold"]))

    # 2. LABEL EVENT
    elif event_type == AnnotationEventType.LABEL.value:
        rect = safe_clamp_rect(coords.get("rect", [10, 10, 120, 40]), canvas_w, canvas_h, max_y=max_safe_y)
        fill_col = to_rgba(props.get("fill_color"), pal.get("card_bg", (15, 23, 42, 235)))
        stroke_col = to_rgba(props.get("stroke_color"), pal.get("accent_color", (245, 158, 11, 245)))
        text_col = to_rgba(props.get("text_color"), pal.get("accent_color", (253, 224, 71, 255)))
        stroke_w = int(props.get("stroke_width", 2))
        draw.rounded_rectangle(rect, radius=5, fill=fill_col, outline=stroke_col, width=stroke_w)
        text_str = str(content)
        font_lbl = fonts.get("callout", fonts["small_bold"])
        bbox = draw.textbbox((0, 0), text_str, font=font_lbl)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = max(rect[0] + 4, rect[0] + (rect[2] - rect[0] - tw) // 2)
        ty = max(rect[1] + 2, rect[1] + (rect[3] - rect[1] - th) // 2 - 1)
        draw.text((tx, ty), text_str, fill=text_col, font=font_lbl)

    # 3. SHAPE EVENT
    elif event_type == AnnotationEventType.SHAPE.value:
        stroke_col = to_rgba(props.get("stroke_color"), pal.get("primary_color", (14, 165, 233, 230)))
        stroke_w = int(props.get("stroke_width", 3))
        if props.get("pulse"):
            pulse_factor = 0.75 + 0.25 * math.sin(current_time * 4.0)
            stroke_col = (stroke_col[0], stroke_col[1], stroke_col[2], int(stroke_col[3] * pulse_factor))
        if "points" in coords:
            pts = validate_and_sanitize_points(coords["points"], canvas_w, canvas_h, max_safe_y=max_safe_y)
            if len(pts) >= 2:
                draw.line(pts + [pts[0]], fill=stroke_col, width=stroke_w)
        elif "rect" in coords:
            r = safe_clamp_rect(coords["rect"], canvas_w, canvas_h, max_y=max_safe_y)
            fill_c = to_rgba(props.get("fill_color"), default=None) if props.get("fill_color") else None
            draw.rectangle(r, fill=fill_c, outline=stroke_col, width=stroke_w)

    # 4. DIAGRAM EVENT
    elif event_type == AnnotationEventType.DIAGRAM.value:
        rect = safe_clamp_rect(coords.get("rect", [890, 420, 1555, 740]), canvas_w, canvas_h, max_y=max_safe_y)
        stroke_col = to_rgba(props.get("stroke_color"), pal.get("primary_color", (56, 189, 248, 255)))
        stroke_w = int(props.get("stroke_width", 2))
        if content == "90°" or (rect[2] - rect[0] <= 55 and rect[3] - rect[1] <= 55):
            marker_box = [(rect[0], rect[1]), (rect[2], rect[1]), (rect[2], rect[3])]
            draw.line(marker_box, fill=stroke_col, width=stroke_w)
            draw.text((rect[2] + 6, rect[1] - 4), "90°", fill=stroke_col, font=fonts.get("small_bold", fonts["badge"]))
        else:
            draw.rounded_rectangle(rect, radius=6, outline=stroke_col, width=stroke_w)
            if content:
                draw.text((rect[0] + 8, rect[1] + 6), str(content)[:30], fill=stroke_col, font=fonts.get("badge", fonts["small_bold"]))

    # 5. ARROW EVENT
    elif event_type == AnnotationEventType.ARROW.value:
        start = coords.get("start", [100, 100])
        end = coords.get("end", [200, 200])
        p1 = (max(0, min(int(start[0]), canvas_w - 2)), max(0, min(int(start[1]), max_safe_y - 2)))
        p2 = (max(0, min(int(end[0]), canvas_w - 2)), max(0, min(int(end[1]), max_safe_y - 2)))
        # Reject cross-screen arrows
        if abs(p2[0] - p1[0]) > 0.42 * canvas_w and abs(p2[1] - p1[1]) > 0.42 * canvas_h:
            return
        col = to_rgba(props.get("stroke_color"), pal.get("accent_color", (245, 158, 11, 245)))
        w_stroke = int(props.get("stroke_width", 3))
        draw.line([p1, p2], fill=col, width=w_stroke)
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        ang = math.atan2(dy, dx)
        head = float(props.get("arrowhead_size", 14))
        h1 = (int(p2[0] + head * math.cos(ang + math.pi * 0.85)), int(p2[1] + head * math.sin(ang + math.pi * 0.85)))
        h2 = (int(p2[0] + head * math.cos(ang - math.pi * 0.85)), int(p2[1] + head * math.sin(ang - math.pi * 0.85)))
        draw.polygon([p2, h1, h2], fill=col)
        if content:
            draw.text(((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2 - 12), str(content), fill=col, font=fonts.get("small_bold", fonts["badge"]))

    # 6. LINE EVENT
    elif event_type == AnnotationEventType.LINE.value:
        stroke_col = to_rgba(props.get("stroke_color"), (255, 255, 255, 255))
        stroke_w = int(props.get("stroke_width", 2))
        if "points" in coords:
            pts = validate_and_sanitize_points(coords["points"], canvas_w, canvas_h, max_safe_y=max_safe_y)
            if len(pts) >= 2:
                draw.line(pts, fill=stroke_col, width=stroke_w)
        elif "start" in coords and "end" in coords:
            start = coords["start"]
            end = coords["end"]
            p1 = (max(0, min(int(start[0]), canvas_w - 2)), max(0, min(int(start[1]), max_safe_y - 2)))
            p2 = (max(0, min(int(end[0]), canvas_w - 2)), max(0, min(int(end[1]), max_safe_y - 2)))
            if abs(p2[0] - p1[0]) <= 0.42 * canvas_w or abs(p2[1] - p1[1]) <= 0.42 * canvas_h:
                draw.line([p1, p2], fill=stroke_col, width=stroke_w)

    # 7. GRAPH EVENT
    elif event_type == AnnotationEventType.GRAPH.value:
        rect = safe_clamp_rect(coords.get("rect", [900, 450, 1400, 800]), canvas_w, canvas_h, max_y=max_safe_y)
        stroke_col = to_rgba(props.get("stroke_color"), pal.get("primary_color", (56, 189, 248, 255)))
        w_stroke = int(props.get("stroke_width", 2))
        origin = (rect[0] + 30, rect[3] - 30)
        x_end = (rect[2] - 15, rect[3] - 30)
        y_end = (rect[0] + 30, rect[1] + 15)
        draw.line([origin, x_end], fill=stroke_col, width=w_stroke)
        draw.line([origin, y_end], fill=stroke_col, width=w_stroke)
        draw.polygon([x_end, (x_end[0] - 8, x_end[1] - 5), (x_end[0] - 8, x_end[1] + 5)], fill=stroke_col)
        draw.polygon([y_end, (y_end[0] - 5, y_end[1] + 8), (y_end[0] + 5, y_end[1] + 8)], fill=stroke_col)
        draw.text((x_end[0] - 10, x_end[1] + 8), "x", fill=stroke_col, font=fonts["small_bold"])
        draw.text((y_end[0] - 18, y_end[1] - 4), "y", fill=stroke_col, font=fonts["small_bold"])
        draw.text((origin[0] - 15, origin[1] + 4), "0", fill=stroke_col, font=fonts["badge"])
        if content:
            draw.text((rect[0] + 40, rect[1] + 10), str(content)[:40], fill=stroke_col, font=fonts["small_bold"])

    # 8. TEXT EVENT
    elif event_type == AnnotationEventType.TEXT.value:
        if role == PedagogicalRole.FINAL_ANSWER.value or event.get("id") in ("evt_07_final_answer", "evt_final_ans"):
            rect = safe_clamp_rect(coords.get("rect", [915, 345, 1530, 398]), canvas_w, canvas_h, max_y=max_safe_y)
            fill_col = to_rgba(props.get("fill_color"), pal.get("final_answer_bg", (6, 78, 59, 250)))
            stroke_col = to_rgba(props.get("stroke_color"), pal.get("final_answer_border", (52, 211, 153, 255)))
            draw.rounded_rectangle(rect, radius=8, fill=fill_col, outline=stroke_col, width=2)
            font_ans = fonts.get("card_badge", fonts.get("large_bold"))
            text_str = str(content)
            draw.text((rect[0] + 16, rect[1] + max(4, (rect[3] - rect[1] - 24) // 2)), text_str[:60], fill=to_rgba(props.get("text_color"), (236, 253, 245, 255)), font=font_ans)
        elif role == PedagogicalRole.INTRODUCTION.value or event.get("id") == "evt_01_intro":
            rect = safe_clamp_rect(coords.get("rect", [60, 18, 1540, 62]), canvas_w, canvas_h, max_y=max_safe_y)
            fill_col = to_rgba(props.get("fill_color"), pal.get("card_bg", (15, 23, 42, 235)))
            stroke_col = to_rgba(props.get("stroke_color"), pal.get("card_border", (56, 189, 248, 160)))
            draw.rounded_rectangle(rect, radius=6, fill=fill_col, outline=stroke_col, width=1)
            font_intro = fonts.get("card_header", fonts.get("small_bold"))
            draw.text((rect[0] + 16, rect[1] + 8), str(content)[:65], fill=to_rgba(props.get("text_color"), pal.get("accent_color", (245, 158, 11, 255))), font=font_intro)
        else:
            if "rect" in coords:
                rect = safe_clamp_rect(coords["rect"], canvas_w, canvas_h, max_y=max_safe_y)
                fill_col = to_rgba(props.get("fill_color"), default=None) if props.get("fill_color") else None
                stroke_col = to_rgba(props.get("stroke_color"), default=None) if props.get("stroke_color") else None
                if fill_col or stroke_col:
                    draw.rounded_rectangle(rect, radius=5, fill=fill_col, outline=stroke_col, width=int(props.get("stroke_width", 1)))
                draw.text((rect[0] + 8, rect[1] + 6), str(content), fill=to_rgba(props.get("text_color"), (248, 250, 252, 255)), font=fonts.get("regular", fonts["small_bold"]))
            elif "point" in coords:
                pt = (int(coords["point"][0]), int(coords["point"][1]))
                draw.text(pt, str(content), fill=to_rgba(props.get("text_color"), (248, 250, 252, 255)), font=fonts.get("regular", fonts["small_bold"]))

    # 9 & 10. STANDALONE EQUATION & STEP_EXPLANATION (Outside solution card)
    elif event_type in (AnnotationEventType.EQUATION.value, AnnotationEventType.STEP_EXPLANATION.value):
        if "rect" in coords:
            rect = safe_clamp_rect(coords["rect"], canvas_w, canvas_h, max_y=max_safe_y)
            draw.rounded_rectangle(rect, radius=5, fill=to_rgba(pal.get("card_bg"), (15, 23, 42, 240)), outline=to_rgba(pal.get("card_border"), (56, 189, 248, 180)))
            txt = content.get("equation", str(content)) if isinstance(content, dict) else str(content)
            draw.text((rect[0] + 10, rect[1] + 6), txt, fill=to_rgba(props.get("text_color"), (248, 250, 252, 255)), font=fonts.get("card_math", fonts["small_bold"]))
        end = coords.get("end", [200, 200])
        p1 = (int(start[0]), int(start[1]))
        p2 = (int(end[0]), int(end[1]))
        col = to_rgba(props.get("stroke_color"), pal.get("accent_color", (245, 158, 11, 245)))
        w_stroke = int(props.get("stroke_width", 3))
        draw.line([p1, p2], fill=col, width=w_stroke)
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        ang = math.atan2(dy, dx)
        head = float(props.get("arrowhead_size", 14))
        h1 = (int(p2[0] + head * math.cos(ang + math.pi * 0.85)), int(p2[1] + head * math.sin(ang + math.pi * 0.85)))
        h2 = (int(p2[0] + head * math.cos(ang - math.pi * 0.85)), int(p2[1] + head * math.sin(ang - math.pi * 0.85)))
        draw.polygon([p2, h1, h2], fill=col)
        if content:
            draw.text(((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2 - 12), str(content), fill=col, font=fonts.get("small_bold", fonts["badge"]))

    # 6. LINE EVENT
    elif event_type == AnnotationEventType.LINE.value:
        stroke_col = to_rgba(props.get("stroke_color"), (255, 255, 255, 255))
        stroke_w = int(props.get("stroke_width", 2))
        if "points" in coords:
            pts = [(int(p[0]), int(p[1])) for p in coords["points"]]
            draw.line(pts, fill=stroke_col, width=stroke_w)
        elif "start" in coords and "end" in coords:
            p1 = (int(coords["start"][0]), int(coords["start"][1]))
            p2 = (int(coords["end"][0]), int(coords["end"][1]))
            draw.line([p1, p2], fill=stroke_col, width=stroke_w)

    # 7. GRAPH EVENT
    elif event_type == AnnotationEventType.GRAPH.value:
        rect = safe_clamp_rect(coords.get("rect", [900, 450, 1400, 800]), canvas_w, canvas_h, max_y=max_safe_y)
        stroke_col = to_rgba(props.get("stroke_color"), pal.get("primary_color", (56, 189, 248, 255)))
        w_stroke = int(props.get("stroke_width", 2))
        origin = (rect[0] + 30, rect[3] - 30)
        x_end = (rect[2] - 15, rect[3] - 30)
        y_end = (rect[0] + 30, rect[1] + 15)
        draw.line([origin, x_end], fill=stroke_col, width=w_stroke)
        draw.line([origin, y_end], fill=stroke_col, width=w_stroke)
        draw.polygon([x_end, (x_end[0] - 8, x_end[1] - 5), (x_end[0] - 8, x_end[1] + 5)], fill=stroke_col)
        draw.polygon([y_end, (y_end[0] - 5, y_end[1] + 8), (y_end[0] + 5, y_end[1] + 8)], fill=stroke_col)
        draw.text((x_end[0] - 10, x_end[1] + 8), "x", fill=stroke_col, font=fonts["small_bold"])
        draw.text((y_end[0] - 18, y_end[1] - 4), "y", fill=stroke_col, font=fonts["small_bold"])
        draw.text((origin[0] - 15, origin[1] + 4), "0", fill=stroke_col, font=fonts["badge"])
        if content:
            draw.text((rect[0] + 40, rect[1] + 10), str(content)[:40], fill=stroke_col, font=fonts["small_bold"])

    # 8. TEXT EVENT (Intro, Final Answer, or General Text)
    elif event_type == AnnotationEventType.TEXT.value:
        if role == PedagogicalRole.FINAL_ANSWER.value or event.get("id") in ("evt_07_final_answer", "evt_final_ans"):
            rect = safe_clamp_rect(coords.get("rect", [920, 355, 1500, 395]), canvas_w, canvas_h, max_y=max_safe_y)
            fill_col = to_rgba(props.get("fill_color"), pal.get("final_answer_bg", (6, 78, 59, 250)))
            stroke_col = to_rgba(props.get("stroke_color"), pal.get("final_answer_border", (52, 211, 153, 255)))
            draw.rounded_rectangle(rect, radius=6, fill=fill_col, outline=stroke_col, width=2)
            font_ans = fonts.get("card_badge", fonts.get("large_bold"))
            text_str = str(content)
            draw.text((rect[0] + 15, rect[1] + max(4, (rect[3] - rect[1] - 22) // 2)), text_str[:65], fill=to_rgba(props.get("text_color"), (236, 253, 245, 255)), font=font_ans)
        elif role == PedagogicalRole.INTRODUCTION.value or event.get("id") == "evt_01_intro":
            rect = safe_clamp_rect(coords.get("rect", [920, 245, 1500, 280]), canvas_w, canvas_h, max_y=max_safe_y)
            fill_col = to_rgba(props.get("fill_color"), pal.get("card_bg", (15, 23, 42, 240)))
            stroke_col = to_rgba(props.get("stroke_color"), pal.get("card_border", (56, 189, 248, 180)))
            draw.rounded_rectangle(rect, radius=6, fill=fill_col, outline=stroke_col, width=1)
            font_intro = fonts.get("card_header", fonts.get("small_bold"))
            draw.text((rect[0] + 12, rect[1] + 6), str(content)[:65], fill=to_rgba(props.get("text_color"), pal.get("accent_color", (245, 158, 11, 255))), font=font_intro)
        else:
            if "rect" in coords:
                rect = safe_clamp_rect(coords["rect"], canvas_w, canvas_h, max_y=max_safe_y)
                fill_col = to_rgba(props.get("fill_color"), default=None) if props.get("fill_color") else None
                stroke_col = to_rgba(props.get("stroke_color"), default=None) if props.get("stroke_color") else None
                if fill_col or stroke_col:
                    draw.rounded_rectangle(rect, radius=5, fill=fill_col, outline=stroke_col, width=int(props.get("stroke_width", 1)))
                draw.text((rect[0] + 8, rect[1] + 6), str(content), fill=to_rgba(props.get("text_color"), (248, 250, 252, 255)), font=fonts.get("regular", fonts["small_bold"]))
            elif "point" in coords:
                pt = (int(coords["point"][0]), int(coords["point"][1]))
                draw.text(pt, str(content), fill=to_rgba(props.get("text_color"), (248, 250, 252, 255)), font=fonts.get("regular", fonts["small_bold"]))

    # 9 & 10. STANDALONE EQUATION & STEP_EXPLANATION (Outside solution card)
    elif event_type in (AnnotationEventType.EQUATION.value, AnnotationEventType.STEP_EXPLANATION.value):
        if "rect" in coords:
            rect = safe_clamp_rect(coords["rect"], canvas_w, canvas_h, max_y=max_safe_y)
            draw.rounded_rectangle(rect, radius=5, fill=to_rgba(pal.get("card_bg"), (15, 23, 42, 240)), outline=to_rgba(pal.get("card_border"), (56, 189, 248, 180)))
            txt = content.get("equation", str(content)) if isinstance(content, dict) else str(content)
            draw.text((rect[0] + 10, rect[1] + 6), txt, fill=to_rgba(props.get("text_color"), (248, 250, 252, 255)), font=fonts.get("card_math", fonts["small_bold"]))


def render_dynamic_annotation_frame(
    base_image: Image.Image,
    current_time: float,
    total_duration: float,
    plan: Dict[str, Any],
    fonts: Dict[str, ImageFont.ImageFont],
    timeline: Optional[List[Dict[str, Any]]] = None,
) -> Image.Image:
    """
    Render a single video frame from a validated subject-independent AnnotationPlan.
    Handles temporal lifecycles, structured whiteboard layout, equation visibility,
    and live subtitles without collisions.
    """
    frame = base_image.copy()
    draw = ImageDraw.Draw(frame, "RGBA")
    w, h = frame.size

    subject = plan.get("subject", "General Academic")
    palette = SUBJECT_STYLING.get(subject, SUBJECT_STYLING.get("General Academic", {}))

    # 1. Determine active subtitle from timeline or plan segments
    active_subtitle = ""
    segments_to_check = timeline or []
    if not segments_to_check:
        segments_to_check = plan.get("metadata", {}).get("transcript_segments", [])
    for seg in segments_to_check:
        s_start = float(seg.get("start", seg.get("start_time", 0.0)))
        s_end = float(seg.get("end", seg.get("end_time", 0.0)))
        if s_start <= current_time <= s_end:
            active_subtitle = seg.get("text", "")
            break
        elif current_time > s_start:
            active_subtitle = seg.get("text", "")

    # 2. Separate solution card events from canvas events
    events = plan.get("events", [])
    layout_zones = plan.get("layout_zones", {})
    card_rect = safe_clamp_rect(layout_zones.get("solution_card", [890, 70, 1555, 385]), canvas_w=w, canvas_h=h, max_y=int(h * 0.92))

    active_events = [e for e in events if float(e.get("start_time", 0.0)) <= current_time <= float(e.get("end_time", total_duration))]

    # Solution events (equations, step explanations, calculation steps)
    solution_events = [
        e for e in events
        if e.get("type") in ("equation", "step_explanation")
        or e.get("pedagogical_role") in ("formula_statement", "calculation_step")
        or "card_rect" in e.get("coordinates", {})
    ]

    min_solution_start = min([float(e.get("start_time", 0.0)) for e in solution_events]) if solution_events else float("inf")
    has_card_active = current_time >= min_solution_start

    # Identify final answer event
    fa_event = next((e for e in events if e.get("pedagogical_role") == "final_answer" or e.get("id") == "evt_07_final_answer"), None)
    has_final_active = bool(fa_event and current_time >= float(fa_event.get("start_time", 34.0)))

    # 3. Draw Solution Card container if active
    if has_card_active:
        card_fill = to_rgba(palette.get("card_bg"), (15, 23, 42, 225))
        card_border = to_rgba(palette.get("card_border"), (56, 189, 248, 200))
        draw.rounded_rectangle(card_rect, radius=10, fill=card_fill, outline=card_border, width=2)

        # Whiteboard Title Header
        topic_title = plan.get("topic", "Whiteboard Solution")
        card_header_text = f"TEACHER WHITEBOARD SOLUTION  |  {subject.upper()}  |  {topic_title}"
        if len(card_header_text) > 65:
            card_header_text = card_header_text[:62] + "..."
        header_color = to_rgba(palette.get("text_secondary", (148, 163, 184, 255)))
        draw.text((card_rect[0] + 20, card_rect[1] + 10), card_header_text, fill=header_color, font=fonts.get("card_header", fonts["small_bold"]))
        draw.line([(card_rect[0] + 20, card_rect[1] + 34), (card_rect[2] - 20, card_rect[1] + 34)], fill=(51, 65, 85, 220), width=1)

        # Active calculation steps inside card
        active_steps = [e for e in solution_events if float(e.get("start_time", 0.0)) <= current_time]
        active_steps.sort(key=lambda x: float(x.get("start_time", 0.0)))

        # Dynamic vertical spacing based on card height and number of steps
        avail_h = (card_rect[3] - 56) - (card_rect[1] + 38)
        total_steps_count = max(1, len(solution_events))
        line_height = max(22, min(32, int(avail_h / total_steps_count)))
        font_math = fonts.get("card_math", fonts.get("math_bold", fonts["small_bold"]))
        if line_height < 26:
            font_math = fonts.get("small_bold", font_math)

        for idx, s in enumerate(active_steps):
            c = s.get("content", "")
            if isinstance(c, dict):
                eq_text = c.get("equation") or c.get("step_text") or c.get("explanation") or str(c)
            else:
                eq_text = str(c)

            # Determine whether this step is the currently highlighted active step
            is_current = (idx == len(active_steps) - 1 and not has_final_active)
            if is_current:
                step_color = (56, 189, 248, 255)   # Vibrant Sky Blue / Cyan highlight
                prefix = "▶  "
            else:
                step_color = (248, 250, 252, 255)  # Clean White
                prefix = "✓  "

            if eq_text.startswith("Formula:") or eq_text.startswith("Step "):
                line_str = f"{prefix}{eq_text}"
            else:
                step_num = idx + 1
                line_str = f"{prefix}Step {step_num}:  {eq_text}"

            # Progressive handwriting / typewriter animation synchronized to speech
            step_start = float(s.get("start_time", 0.0))
            elapsed = current_time - step_start
            write_duration = 1.4
            if is_current and elapsed < write_duration and elapsed >= 0.0:
                char_ratio = max(0.12, min(1.0, elapsed / write_duration))
                visible_chars = max(4, int(len(line_str) * char_ratio))
                display_str = line_str[:visible_chars] + " ✎"
            else:
                display_str = line_str

            sy = card_rect[1] + 38 + idx * line_height
            if sy + 18 <= card_rect[3] - 48:
                draw.text((card_rect[0] + 25, sy), display_str[:65], fill=step_color, font=font_math)

        # Draw Final Answer Badge inside card if active
        if has_final_active and fa_event:
            fa_start = float(fa_event.get("start_time", 34.0))
            fa_elapsed = current_time - fa_start
            fa_write_dur = 1.0
            ans_rect = [card_rect[0] + 16, card_rect[3] - 52, card_rect[2] - 16, card_rect[3] - 8]
            draw.rounded_rectangle(ans_rect, radius=8, fill=(6, 78, 59, 250), outline=(16, 185, 129, 255), width=2)
            ans_raw = str(fa_event.get("content", "x = 5 cm"))
            ans_display = ans_raw if ans_raw.startswith("🎯") else f"🎯 {ans_raw}"
            if fa_elapsed < fa_write_dur and fa_elapsed >= 0.0:
                ratio = max(0.2, min(1.0, fa_elapsed / fa_write_dur))
                ans_display = ans_display[:int(len(ans_display) * ratio)] + " ✎"
            draw.text((ans_rect[0] + 18, ans_rect[1] + 10), ans_display[:60], fill=(236, 253, 245, 255), font=fonts.get("card_badge", fonts["large_bold"]))

    # 4. Render non-card active events
    card_event_ids = {e.get("id") for e in solution_events}
    if fa_event:
        card_event_ids.add(fa_event.get("id"))

    for event in active_events:
        if event.get("id") in card_event_ids:
            continue

        # Layout collision guard: Never render non-card events over the solution card
        coords = event.get("coordinates", {})
        ev_rect = coords.get("rect") or coords.get("target_region")
        if ev_rect and has_card_active and isinstance(ev_rect, (list, tuple)) and len(ev_rect) >= 4:
            ox1 = max(ev_rect[0], card_rect[0])
            oy1 = max(ev_rect[1], card_rect[1])
            ox2 = min(ev_rect[2], card_rect[2])
            oy2 = min(ev_rect[3], card_rect[3])
            if ox1 < ox2 and oy1 < oy2:
                # Event overlaps active solution card - suppress to prevent occluding teacher steps
                continue

        try:
            draw_dynamic_event(
                draw=draw,
                event=event,
                current_time=current_time,
                fonts=fonts,
                canvas_w=w,
                canvas_h=h,
                palette=palette,
            )
        except Exception:
            pass

    # 5. Live Subtitle & Playback Progress Bar (Bottom area: y: 835 to 900)
    sub_top = max(835, int(h * 0.92))
    sub_bg = [0, sub_top, w, h]
    draw.rectangle(sub_bg, fill=(9, 13, 22, 245))
    draw.line([(0, sub_top), (w, sub_top)], fill=(30, 41, 59, 255), width=1)

    # Live Speaker Icon & Subtitle text
    draw.rounded_rectangle([25, sub_top + 12, 95, sub_top + 40], radius=6, fill=(16, 185, 129, 200))
    draw.text((36, sub_top + 17), "TEACHER", fill=(2, 44, 34, 255), font=fonts["badge"])

    sub_display = active_subtitle if active_subtitle else "Listening to explanation..."
    if len(sub_display) > 85:
        sub_display = sub_display[:82] + "..."
    draw.text((115, sub_top + 15), f'"{sub_display}"', fill=(241, 245, 249, 255), font=fonts["subtitle"])

    # Time code on right
    mins_cur = int(current_time) // 60
    secs_cur = int(current_time) % 60
    mins_tot = int(total_duration) // 60
    secs_tot = int(total_duration) % 60
    time_str = f"{mins_cur:02d}:{secs_cur:02d} / {mins_tot:02d}:{secs_tot:02d}"
    draw.text((w - 180, sub_top + 17), time_str, fill=(148, 163, 184, 255), font=fonts["small_bold"])

    # Horizontal progress line at very bottom
    prog_pct = min(1.0, current_time / max(1.0, total_duration))
    draw.line([(0, h - 3), (int(w * prog_pct), h - 3)], fill=(56, 189, 248, 255), width=3)

    return frame


def render_annotation_frame(
    base_image: Image.Image,
    current_time: float,
    total_duration: float,
    timeline: List[Dict[str, Any]],
    fonts: Dict[str, ImageFont.ImageFont],
    annotation_plan: Optional[Dict[str, Any]] = None,
) -> Image.Image:
    """
    Render a single video frame with synchronized annotations.
    If annotation_plan is provided, routes dynamically to render_dynamic_annotation_frame.
    Otherwise preserves Phase 4/5 Pythagoras reference rendering.
    """
    if annotation_plan is not None:
        return render_dynamic_annotation_frame(
            base_image=base_image,
            current_time=current_time,
            total_duration=total_duration,
            plan=annotation_plan,
            fonts=fonts,
            timeline=timeline,
        )

    frame = base_image.copy()
    draw = ImageDraw.Draw(frame, "RGBA")
    w, h = frame.size

    # Find active transcript segment
    active_subtitle = ""
    for seg in timeline:
        if seg["start"] <= current_time <= seg["end"]:
            active_subtitle = seg["text"]
            break
        elif current_time > seg["start"]:
            active_subtitle = seg["text"]

    # -------------------------------------------------------------
    # 1. Diagram Visual Annotations (Right area: x ~ 880 to 1350)
    # Triangle Vertices in sample_question.png:
    # V_top = (929, 412), V_corner = (929, 690), V_right = (1304, 690)
    # -------------------------------------------------------------
    v_top = (929, 412)
    v_corner = (929, 690)
    v_right = (1304, 690)

    # Highlight Right-Angled Triangle outline (from t >= 5.84s)
    if current_time >= 5.84:
        # Animated pulsating cyan glow
        pulse = 0.75 + 0.25 * math.sin(current_time * 4.0)
        alpha = int(230 * pulse)
        glow_color = (14, 165, 233, alpha)  # Sky blue / cyan
        draw.line([v_top, v_corner, v_right, v_top], fill=glow_color, width=4)

        # Highlight right-angle square marker at corner
        # Corner box 40x40 px matching diagram marker
        marker_box = [(v_corner[0], v_corner[1] - 38), (v_corner[0] + 38, v_corner[1] - 38), (v_corner[0] + 38, v_corner[1])]
        draw.line(marker_box, fill=(56, 189, 248, 255), width=3)
        draw.text((v_corner[0] + 45, v_corner[1] - 35), "90°", fill=(56, 189, 248, 255), font=fonts["small_bold"])

    # Highlight Perpendicular Sides (3 cm and 4 cm) from t >= 8.40s
    if current_time >= 8.40:
        gold_color = (245, 158, 11, 245)  # Amber / Gold
        # Vertical side highlight (Side a = 3 cm)
        draw.line([v_top, v_corner], fill=gold_color, width=5)
        # Callout badge for Side a placed cleanly inside triangle without overlapping original "3 cm"
        draw.rounded_rectangle([945, 534, 1055, 566], radius=5, fill=(15, 23, 42, 235), outline=gold_color, width=2)
        draw.text((953, 540), "a = 3 cm", fill=(253, 224, 71, 255), font=fonts.get("callout", fonts["small_bold"]))

        # Horizontal side highlight (Side b = 4 cm)
        draw.line([v_corner, v_right], fill=gold_color, width=5)
        # Callout badge for Side b placed cleanly below original "4 cm" label without overlapping it
        draw.rounded_rectangle([1075, 750, 1185, 782], radius=5, fill=(15, 23, 42, 235), outline=gold_color, width=2)
        draw.text((1083, 756), "b = 4 cm", fill=(253, 224, 71, 255), font=fonts.get("callout", fonts["small_bold"]))

    # Highlight Hypotenuse (x cm) from t >= 12.88s
    if current_time >= 12.88:
        cyan_glow = (6, 182, 212, 245)
        draw.line([v_top, v_right], fill=cyan_glow, width=5)
        # Callout badge placed cleanly above hypotenuse without overlapping original "x cm"
        draw.rounded_rectangle([1225, 455, 1385, 488], radius=5, fill=(15, 23, 42, 235), outline=cyan_glow, width=2)
        draw.text((1235, 461), "Hypotenuse = x", fill=(103, 232, 249, 255), font=fonts.get("callout", fonts["small_bold"]))

    # -------------------------------------------------------------
    # 2. Progressive Whiteboard Calculation Card (Top-right area: x: 905 to 1515, y: 242 to 404)
    # Positioned above the triangle diagram so it NEVER covers any question statement text or instructions.
    # -------------------------------------------------------------
    if current_time >= 15.0:
        card_rect = [905, 242, 1515, 404]
        draw.rounded_rectangle(card_rect, radius=10, fill=(15, 23, 42, 250), outline=(56, 189, 248, 180), width=2)

        # Whiteboard Title Header
        draw.text((925, 252), "TEACHER SOLUTION  |  Pythagoras Theorem: a² + b² = c²", fill=(148, 163, 184, 255), font=fonts.get("card_header", fonts["small_bold"]))
        draw.line([(925, 274), (1495, 274)], fill=(51, 65, 85, 220), width=1)

        font_math = fonts.get("card_math", fonts["math_bold"])

        # Row 1 (y = 283): Step 1 & Step 2
        # Step 1: x² = 3² + 4² (from t >= 15.92s)
        if current_time >= 15.92:
            draw.text((925, 283), "Step 1:  x² = 3² + 4²", fill=(248, 250, 252, 255), font=font_math)

        # Step 2: 3² = 9 and 4² = 16 (from t >= 21.68s)
        if current_time >= 21.68:
            draw.text((1215, 283), "Step 2:  3² = 9,  4² = 16", fill=(248, 250, 252, 255), font=font_math)

        # Row 2 (y = 317): Step 3 & Step 4
        # Step 3: x² = 9 + 16 = 25 (from t >= 25.52s)
        if current_time >= 25.52:
            draw.text((925, 317), "Step 3:  x² = 9 + 16 = 25", fill=(56, 189, 248, 255), font=font_math)

        # Step 4: x = √25 = 5 cm (from t >= 30.16s)
        if current_time >= 30.16:
            draw.text((1215, 317), "Step 4:  x = √25 = 5 cm", fill=(52, 211, 153, 255), font=font_math)

        # Row 3 (y = 355 to 394): Final Answer Announcement Badge (from t >= 34.32s)
        if current_time >= 34.32:
            badge_rect = [920, 355, 1500, 394]
            draw.rounded_rectangle(badge_rect, radius=6, fill=(6, 78, 59, 245), outline=(16, 185, 129, 255), width=2)
            draw.text((935, 363), "FINAL ANSWER:  x = 5 cm  (Hypotenuse Length)", fill=(236, 253, 245, 255), font=fonts.get("card_badge", fonts["large_bold"]))

    # -------------------------------------------------------------
    # 3. Live Subtitle & Playback Progress Bar (Bottom area: y: 835 to 900)
    # -------------------------------------------------------------
    sub_bg = [0, 835, w, 900]
    draw.rectangle(sub_bg, fill=(9, 13, 22, 245))
    draw.line([(0, 835), (w, 835)], fill=(30, 41, 59, 255), width=1)

    # Live Speaker Icon & Subtitle text
    draw.rounded_rectangle([25, 847, 95, 875], radius=6, fill=(16, 185, 129, 200))
    draw.text((36, 852), "TEACHER", fill=(2, 44, 34, 255), font=fonts["badge"])

    sub_display = active_subtitle if active_subtitle else "Listening to explanation..."
    if len(sub_display) > 85:
        sub_display = sub_display[:82] + "..."
    draw.text((115, 850), f'"{sub_display}"', fill=(241, 245, 249, 255), font=fonts["subtitle"])

    # Time code on right
    mins_cur = int(current_time) // 60
    secs_cur = int(current_time) % 60
    mins_tot = int(total_duration) // 60
    secs_tot = int(total_duration) % 60
    time_str = f"{mins_cur:02d}:{secs_cur:02d} / {mins_tot:02d}:{secs_tot:02d}"
    draw.text((w - 180, 852), time_str, fill=(148, 163, 184, 255), font=fonts["small_bold"])

    # Horizontal progress line at very bottom
    prog_pct = min(1.0, current_time / max(1.0, total_duration))
    draw.line([(0, 897), (int(w * prog_pct), 897)], fill=(56, 189, 248, 255), width=3)

    return frame


def generate_annotated_video(
    image_path: str | Path,
    audio_path: str | Path,
    transcript_path: str | Path,
    analysis_path: str | Path,
    output_mp4_path: str | Path = OUTPUTS_DIR / "annotated_video.mp4",
    fps: int = 24,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    annotation_plan: Optional[Union[Dict[str, Any], str, Path]] = None,
) -> Dict[str, Any]:
    """
    Synthesize complete synchronized annotated MP4 video using OpenCV/Pillow frames and FFmpeg.

    Args:
        image_path: Question image file.
        audio_path: Explanation audio recording file.
        transcript_path: Phase 2 transcript JSON file.
        analysis_path: Phase 3 question analysis JSON file.
        output_mp4_path: Destination path for rendered MP4.
        fps: Frames per second (default: 24).
        progress_callback: Optional callable for progress updates (fraction, message).
        annotation_plan: Optional dynamic AnnotationPlan dict or path to JSON file.

    Returns:
        Dictionary containing render statistics, output path, duration, and file size.
    """
    image_file = Path(image_path)
    audio_file = Path(audio_path)
    transcript_file = Path(transcript_path)
    analysis_file = Path(analysis_path)
    output_mp4 = Path(output_mp4_path)

    # Resolve dynamic annotation plan if passed
    resolved_plan: Optional[Dict[str, Any]] = None
    if annotation_plan is not None:
        if isinstance(annotation_plan, (str, Path)):
            with open(annotation_plan, "r", encoding="utf-8") as pf:
                resolved_plan = json.load(pf)
        elif isinstance(annotation_plan, dict):
            resolved_plan = annotation_plan


    # 1. Validation
    if not image_file.exists():
        raise FileNotFoundError(f"Question image not found: {image_file}")
    if not audio_file.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_file}")
    if not transcript_file.exists():
        raise FileNotFoundError(f"Transcript JSON not found: {transcript_file}")

    # Load metadata
    with open(transcript_file, "r", encoding="utf-8") as f:
        transcript_data = json.load(f)

    question_analysis = {}
    if analysis_file.exists():
        with open(analysis_file, "r", encoding="utf-8") as f:
            question_analysis = json.load(f)

    # 2. Get exact audio duration
    duration = get_audio_duration_seconds(audio_file)
    total_frames = int(duration * fps)
    if total_frames <= 0:
        total_frames = 24 * 37  # Fallback

    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    # 3. Load Base Image & Pre-cache Fonts
    base_pil = Image.open(image_file).convert("RGB")
    width, height = base_pil.size

    # Ensure standard dimensions for H.264 (even dimensions)
    if width % 2 != 0:
        width -= 1
        base_pil = base_pil.crop((0, 0, width, height))
    if height % 2 != 0:
        height -= 1
        base_pil = base_pil.crop((0, 0, width, height))

    fonts = {
        "title": get_available_font(size=24, bold=True),
        "card_header": get_available_font(size=17, bold=True),
        "card_math": get_available_font(size=21, bold=True),
        "card_badge": get_available_font(size=20, bold=True),
        "callout": get_available_font(size=16, bold=True),
        "large_bold": get_available_font(size=22, bold=True),
        "math_bold": get_available_font(size=21, bold=True),
        "regular": get_available_font(size=18, bold=False),
        "small_bold": get_available_font(size=16, bold=True),
        "small": get_available_font(size=15, bold=False),
        "subtitle": get_available_font(size=20, bold=False),
        "badge": get_available_font(size=14, bold=True),
    }

    # 4. Build timeline
    timeline = build_annotation_timeline(transcript_data, question_analysis)

    # 5. Launch FFmpeg Subprocess with Rawvideo Pipe
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "-",               # Video frames from stdin
        "-i", str(audio_file),   # Original audio
        "-c:v", "libx264",
        "-preset", "veryfast",   # Fast rendering on local Mac
        "-crf", "18",            # High visual quality
        "-pix_fmt", "yuv420p",   # Wide compatibility for players & browsers
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",             # Match exact audio length
        str(output_mp4),
    ]

    start_time = time.time()
    if progress_callback:
        progress_callback(0.02, "Initializing FFmpeg encoder...")

    process = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    try:
        for idx in range(total_frames):
            cur_time = idx / fps
            if resolved_plan is not None:
                frame_pil = render_dynamic_annotation_frame(
                    base_image=base_pil,
                    current_time=cur_time,
                    total_duration=duration,
                    plan=resolved_plan,
                    fonts=fonts,
                    timeline=timeline,
                )
            else:
                frame_pil = render_annotation_frame(
                    base_image=base_pil,
                    current_time=cur_time,
                    total_duration=duration,
                    timeline=timeline,
                    fonts=fonts,
                )

            # Convert PIL RGB to OpenCV BGR raw bytes
            frame_np = np.array(frame_pil)
            frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)

            process.stdin.write(frame_bgr.tobytes())

            if progress_callback and (idx % 24 == 0 or idx == total_frames - 1):
                fraction = 0.05 + 0.90 * (idx / total_frames)
                progress_callback(fraction, f"Rendering frame {idx + 1}/{total_frames} ({cur_time:.1f}s / {duration:.1f}s)...")

        process.stdin.close()
        process.wait()

        if process.returncode != 0:
            stderr_out = process.stderr.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"FFmpeg encoding failed (code {process.returncode}): {stderr_out}")

    except Exception as e:
        if process.poll() is None:
            process.kill()
        raise e

    render_time = round(time.time() - start_time, 2)
    file_size_mb = round(output_mp4.stat().st_size / (1024 * 1024), 2)

    if progress_callback:
        progress_callback(1.0, "Video synthesis complete!")

    return {
        "output_path": output_mp4,
        "duration_seconds": round(duration, 2),
        "total_frames": total_frames,
        "fps": fps,
        "resolution": f"{width}x{height}",
        "file_size_mb": file_size_mb,
        "render_time_seconds": render_time,
    }
