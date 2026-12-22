"""Head-region spatial association for helmet-wearing compliance.

YOLO predicts ``person``, ``helmet`` and ``no-helmet`` boxes independently.
The detector itself does not answer "which person is wearing a helmet".
This module turns the independent detections into person-level decisions by
matching each person's estimated head region with helmet/head boxes.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence, Union

Box = Sequence[float]
Detection = Dict[str, Any]
ClassNames = Union[Mapping[int, str], Sequence[str]]


def _class_name(names: ClassNames, class_id: int) -> str:
    if isinstance(names, Mapping):
        return str(names.get(class_id, class_id))
    return str(names[class_id])


def box_iou(box_a: Box, box_b: Box) -> float:
    """Return intersection-over-union for two ``[x1, y1, x2, y2]`` boxes."""

    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(
        0.0, float(box_a[3]) - float(box_a[1])
    )
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(
        0.0, float(box_b[3]) - float(box_b[1])
    )
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def head_region(
    person_box: Box,
    head_ratio: float = 0.30,
    expand_x: float = 0.06,
    expand_y: float = 0.04,
) -> List[float]:
    """Estimate the head ROI from the top part of a person box.

    The ROI is slightly expanded so that a helmet box whose top edge exceeds
    the person box (common when the helmet is clipped) can still be matched.
    Coordinates are clipped to non-negative values; the image boundary is not
    known here, and YOLO boxes are already clipped to the input image.
    """

    x1, y1, x2, y2 = map(float, person_box)
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    if width <= 0 or height <= 0:
        return [x1, y1, x2, y1]

    pad_x = width * expand_x
    pad_y = height * expand_y
    head_h = height * head_ratio
    return [
        max(0.0, x1 - pad_x),
        max(0.0, y1 - pad_y),
        x2 + pad_x,
        min(y2, y1 + head_h + pad_y),
    ]


def association_score(head_box: Box, object_box: Box) -> tuple[float, float, float]:
    """Score a head/helmet match using IoU and containment.

    A helmet is often smaller than the estimated head ROI, so IoU alone can
    be unnecessarily low. The score combines IoU (0.65) with the fraction of
    the smaller box covered by the intersection (0.35). This keeps the score
    bounded in ``[0, 1]`` and behaves well for both full-head and helmet boxes.
    """

    x1 = max(float(head_box[0]), float(object_box[0]))
    y1 = max(float(head_box[1]), float(object_box[1]))
    x2 = min(float(head_box[2]), float(object_box[2]))
    y2 = min(float(head_box[3]), float(object_box[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    head_area = max(0.0, float(head_box[2]) - float(head_box[0])) * max(
        0.0, float(head_box[3]) - float(head_box[1])
    )
    object_area = max(0.0, float(object_box[2]) - float(object_box[0])) * max(
        0.0, float(object_box[3]) - float(object_box[1])
    )
    smaller = min(head_area, object_area)
    containment = inter / smaller if smaller > 0 else 0.0
    iou = box_iou(head_box, object_box)
    return 0.65 * iou + 0.35 * containment, iou, containment


def _match_one_to_one(
    persons: List[Detection],
    candidates: List[Detection],
    threshold: float,
) -> Dict[int, tuple[int, float, float, float]]:
    """Greedy one-to-one matching, returning person index -> match metadata."""

    pairs: List[tuple[float, float, float, float, int, int]] = []
    for person_index, person in enumerate(persons):
        roi = head_region(person["xyxy"])
        for candidate_index, candidate in enumerate(candidates):
            score, iou, containment = association_score(roi, candidate["xyxy"])
            if score >= threshold:
                # Sort by score, then IoU; the final indices make the result stable.
                pairs.append(
                    (score, iou, containment, -person_index, person_index, candidate_index)
                )

    pairs.sort(reverse=True)
    assigned_persons: set[int] = set()
    assigned_candidates: set[int] = set()
    matches: Dict[int, tuple[int, float, float, float]] = {}
    for score, iou, containment, _, person_index, candidate_index in pairs:
        if person_index in assigned_persons or candidate_index in assigned_candidates:
            continue
        assigned_persons.add(person_index)
        assigned_candidates.add(candidate_index)
        matches[person_index] = (candidate_index, score, iou, containment)
    return matches


def judge_violation(
    boxes: Iterable[Detection],
    class_names: ClassNames,
    head_ratio: float = 0.30,
    iou_thresh: float = 0.30,
) -> List[Dict[str, Any]]:
    """Judge each detected person as safe, violation, or unknown.

    Args:
        boxes: Detections with fields ``cls`` (int), ``xyxy`` (four numbers) and
            optionally ``conf``.
        class_names: Mapping/list from class index to class name.
        head_ratio: Fraction of a person box treated as the head candidate.
        iou_thresh: Minimum association score for a valid match.

    Returns:
        One result per person, each containing the original person box, a
        status string, the estimated head box, match score and matched object.
        Persons matched to a helmet are ``safe``; persons matched to a
        no-helmet box are ``violation``; unmatched persons are ``unknown``.
    """

    all_boxes = list(boxes)
    persons = [
        box for box in all_boxes if _class_name(class_names, int(box["cls"])) == "person"
    ]
    helmets = [
        box for box in all_boxes if _class_name(class_names, int(box["cls"])) == "helmet"
    ]
    no_helmets = [
        box
        for box in all_boxes
        if _class_name(class_names, int(box["cls"])) == "no-helmet"
    ]

    helmet_matches = _match_one_to_one(persons, helmets, iou_thresh)
    remaining_persons = [p for i, p in enumerate(persons) if i not in helmet_matches]
    remaining_indices = [i for i in range(len(persons)) if i not in helmet_matches]
    no_helmet_matches_local = _match_one_to_one(remaining_persons, no_helmets, iou_thresh)
    no_helmet_matches = {
        remaining_indices[local_index]: match
        for local_index, match in no_helmet_matches_local.items()
    }

    results: List[Dict[str, Any]] = []
    for index, person in enumerate(persons):
        roi = head_region(person["xyxy"], head_ratio=head_ratio)
        helmet_match = helmet_matches.get(index)
        no_helmet_match = no_helmet_matches.get(index)

        if helmet_match is not None:
            object_index, score, iou, containment = helmet_match
            status = "safe"
            matched = helmets[object_index]
            matched_type = "helmet"
        elif no_helmet_match is not None:
            object_index, score, iou, containment = no_helmet_match
            status = "violation"
            matched = no_helmets[object_index]
            matched_type = "no-helmet"
        else:
            score = iou = containment = 0.0
            matched = None
            matched_type = None
            status = "unknown"

        results.append(
            {
                "person_id": index + 1,
                "person_box": [float(v) for v in person["xyxy"]],
                "head_box": roi,
                "status": status,
                "score": float(score),
                "iou": float(iou),
                "containment": float(containment),
                "matched_type": matched_type,
                "matched_box": matched["xyxy"] if matched else None,
                "person_conf": float(person.get("conf", 1.0)),
                "matched_conf": float(matched.get("conf", 1.0)) if matched else None,
            }
        )
    return results


def summarize_results(results: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """Return counts used by the UI, CSV log and report figures."""

    return {
        "persons": len(results),
        "safe": sum(1 for item in results if item.get("status") == "safe"),
        "violation": sum(1 for item in results if item.get("status") == "violation"),
        "unknown": sum(1 for item in results if item.get("status") == "unknown"),
    }
