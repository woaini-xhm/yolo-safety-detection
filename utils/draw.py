"""OpenCV drawing utilities for person-level safety decisions."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

STATUS_COLOR = {
    "safe": (46, 160, 67),      # BGR green
    "violation": (42, 42, 220),  # BGR red
    "unknown": (0, 165, 255),    # BGR amber
}
STATUS_TEXT = {"safe": "SAFE", "violation": "VIOLATION", "unknown": "UNKNOWN"}


def _label(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    """Draw a text label with a filled background, keeping it inside the image."""

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    y = max(y, text_h + 8)
    x = min(x, max(0, img.shape[1] - text_w - 8))
    cv2.rectangle(
        img,
        (x, y - text_h - 6),
        (x + text_w + 6, y + baseline + 2),
        color,
        thickness=-1,
    )
    cv2.putText(
        img,
        text,
        (x + 3, y - 2),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_results(
    image: np.ndarray,
    results: Sequence[Dict[str, Any]],
    fps: Optional[float] = None,
) -> np.ndarray:
    """Draw person decisions, matched objects and a top summary bar.

    Args:
        image: BGR image.
        results: Output of :func:`utils.violation.judge_violation`.
        fps: Optional measured inference speed.

    Returns:
        A new annotated BGR image (the input is not modified).
    """

    output = image.copy()
    h, w = output.shape[:2]

    # Draw target boxes first so person labels sit on top.
    for result in results:
        matched_box = result.get("matched_box")
        matched_type = result.get("matched_type")
        if matched_box is None:
            continue
        x1, y1, x2, y2 = map(int, matched_box)
        color = (0, 200, 255) if matched_type == "helmet" else (0, 80, 255)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 1)

    for result in results:
        x1, y1, x2, y2 = map(int, result["person_box"])
        status = result["status"]
        color = STATUS_COLOR[status]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        label = f"P{result['person_id']} {STATUS_TEXT[status]}"
        if result.get("matched_conf") is not None:
            label += f" {result['matched_conf']:.2f}"
        _label(output, label, x1, y1 - 4, color)

        if status == "violation":
            # Show the head region only for violations; this explains the decision.
            hx1, hy1, hx2, hy2 = map(int, result["head_box"])
            cv2.rectangle(output, (hx1, hy1), (hx2, hy2), (0, 0, 255), 1, cv2.LINE_AA)

    safe = sum(1 for item in results if item["status"] == "safe")
    violation = sum(1 for item in results if item["status"] == "violation")
    unknown = sum(1 for item in results if item["status"] == "unknown")

    bar_height = 38
    overlay = output.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_height), (30, 30, 30), -1)
    output = cv2.addWeighted(overlay, 0.84, output, 0.16, 0)
    summary = f"Persons: {len(results)} | Safe: {safe} | Violation: {violation} | Unknown: {unknown}"
    cv2.putText(
        output,
        summary,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    if fps is not None:
        fps_text = f"FPS {fps:.1f}"
        summary_width = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)[0][0]
        fps_width = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
        fps_x = w - fps_width - 12
        # Only draw FPS when it fits to the right of the summary; on small
        # images (e.g. 416x416) the two strings would otherwise overlap.
        if fps_x >= 12 + summary_width + 12:
            cv2.putText(
                output,
                fps_text,
                (fps_x, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (80, 255, 120),
                1,
                cv2.LINE_AA,
            )
    return output
