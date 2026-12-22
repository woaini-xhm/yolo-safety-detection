"""Unit tests for the head-region association algorithm.

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from utils.violation import judge_violation, summarize_results

NAMES = {0: "person", 1: "helmet", 2: "no-helmet"}


def box(cls: int, coords: list[float], conf: float = 0.9) -> dict:
    return {"cls": cls, "xyxy": coords, "conf": conf}


class ViolationTests(unittest.TestCase):
    def test_wearing_helmet_is_safe(self) -> None:
        results = judge_violation(
            [box(0, [100, 100, 220, 400]), box(1, [120, 100, 210, 155])], NAMES
        )
        self.assertEqual(results[0]["status"], "safe")
        self.assertEqual(results[0]["matched_type"], "helmet")

    def test_missing_helmet_is_violation(self) -> None:
        results = judge_violation(
            [box(0, [100, 100, 220, 400]), box(2, [105, 95, 215, 195])], NAMES
        )
        self.assertEqual(results[0]["status"], "violation")
        self.assertEqual(results[0]["matched_type"], "no-helmet")

    def test_no_helmet_box_is_unknown(self) -> None:
        results = judge_violation([box(0, [100, 100, 220, 400])], NAMES)
        self.assertEqual(results[0]["status"], "unknown")

    def test_one_helmet_cannot_satisfy_two_people(self) -> None:
        results = judge_violation(
            [
                box(0, [100, 100, 220, 400]),
                box(0, [300, 100, 420, 400]),
                box(1, [120, 100, 210, 155]),
            ],
            NAMES,
        )
        statuses = [r["status"] for r in results]
        self.assertEqual(statuses.count("safe"), 1)
        self.assertEqual(statuses.count("unknown"), 1)

    def test_far_helmet_is_not_matched(self) -> None:
        results = judge_violation(
            [box(0, [0, 0, 100, 300]), box(1, [300, 300, 360, 350])], NAMES
        )
        self.assertEqual(results[0]["status"], "unknown")

    def test_summary_counts(self) -> None:
        results = judge_violation(
            [
                box(0, [0, 0, 100, 300]),
                box(1, [10, 5, 90, 60]),
                box(0, [400, 0, 500, 300]),
                box(2, [410, 5, 490, 65]),
                box(0, [700, 0, 800, 300]),
            ],
            NAMES,
        )
        self.assertEqual(
            summarize_results(results),
            {"persons": 3, "safe": 1, "violation": 1, "unknown": 1},
        )


if __name__ == "__main__":
    unittest.main()
