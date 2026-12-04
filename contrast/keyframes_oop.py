"""CONTRAST: the same keyframe selector as memories/frames.py:pick_sharpest, written imperatively with a class.

It works for one video, but it keeps state in the object, so the answer depends on what happened before:
  1. `selected=[]` as a default argument is ONE list shared by every selector ever created (a real Python trap),
     so the second video's keyframes silently include the first video's.
  2. Forgetting to call finish() loses the last window's frame - the object is in a half-done state.
The functional version has neither problem: it is a function of its input only, so it can be tested in isolation,
run on many videos in parallel, and re-run with the same answer every time.
"""
from __future__ import annotations


class KeyframeSelector:
    def __init__(self, src_fps: float, target_fps: float, selected: list[int] = []):  # noqa: B006 (the bug on purpose)
        self.src_fps = src_fps
        self.target_fps = target_fps
        self.selected = selected          # BUG: shared between instances
        self.window = 0
        self.best_index: int | None = None
        self.best_score = -1.0

    def feed(self, index: int, score: float) -> None:
        w = int(index * self.target_fps / self.src_fps)
        if w != self.window:              # window finished: remember its winner, start a new one
            if self.best_index is not None:
                self.selected.append(self.best_index)
            self.window = w
            self.best_index, self.best_score = None, -1.0
        if score > self.best_score:
            self.best_index, self.best_score = index, score

    def finish(self) -> list[int]:
        if self.best_index is not None:
            self.selected.append(self.best_index)
            self.best_index = None
        return self.selected


def select_imperative(scores: list[float], src_fps: float, target_fps: float) -> list[int]:
    """Loop-and-mutate style without a class: correct, but every line manages state by hand."""
    out: list[int] = []
    best_i, best_s, window = None, -1.0, 0
    i = 0
    while i < len(scores):
        w = int(i * target_fps / src_fps)
        if w != window:
            if best_i is not None:
                out.append(best_i)
            best_i, best_s, window = None, -1.0, w
        if scores[i] > best_s:
            best_i, best_s = i, scores[i]
        i += 1
    if best_i is not None:
        out.append(best_i)
    return out
