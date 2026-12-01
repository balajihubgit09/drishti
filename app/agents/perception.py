"""Perception agent: quality-gates raw onboard detections before georeferencing."""

from __future__ import annotations

from collections import Counter

from app.agents.base import Agent, MissionState
from app.navic import MAX_HDOP, MIN_SATELLITES


class PerceptionAgent(Agent):
    name = "Perception"
    role = "Rejects frames with a weak NavIC fix, filters detections by confidence and image bounds."

    def run(self, state: MissionState) -> None:
        mission = state.mission
        cam = mission.camera
        kept = Counter[str]()
        rejected_conf = 0
        rejected_bounds = 0
        accepted: dict[int, list[int]] = {}
        weak_fix_frames = 0

        for frame in mission.frames:
            if not navic_fix_ok(frame.navic_satellites, frame.hdop):
                weak_fix_frames += 1
                accepted[frame.frame_id] = []
                continue
            idx: list[int] = []
            for i, det in enumerate(frame.detections):
                if det.confidence < mission.min_confidence:
                    rejected_conf += 1
                    continue
                if det.bbox[2] > cam.width or det.bbox[3] > cam.height:
                    rejected_bounds += 1
                    continue
                kept[det.cls] += 1
                idx.append(i)
            accepted[frame.frame_id] = idx

        total = sum(kept.values())
        state.perception = {
            "frames": len(mission.frames),
            "accepted_detections": total,
            "rejected_low_confidence": rejected_conf,
            "rejected_out_of_bounds": rejected_bounds,
            "frames_rejected_weak_navic_fix": weak_fix_frames,
            "by_class": dict(sorted(kept.items())),
            "accepted_index": accepted,
        }
        self.log(
            state,
            "navic_fix_gate",
            f"Checked the NavIC fix of every frame: {weak_fix_frames} frames dropped "
            f"(fewer than {MIN_SATELLITES} NavIC satellites or HDOP > {MAX_HDOP}); their detections are not georeferenced.",
        )
        self.log(
            state,
            "quality_gate",
            f"Processed {len(mission.frames)} frames: kept {total} detections, dropped {rejected_conf} "
            f"below confidence {mission.min_confidence:.2f} and {rejected_bounds} outside the image.",
        )
        if total == 0:
            state.warnings.append("No detections passed the confidence threshold.")


def navic_fix_ok(satellites: int | None, hdop: float | None) -> bool:
    """A frame is usable unless its NavIC fix is known to be weak (missing values are trusted)."""
    if satellites is not None and satellites < MIN_SATELLITES:
        return False
    return not (hdop is not None and hdop > MAX_HDOP)
