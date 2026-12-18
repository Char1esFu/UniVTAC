"""The generic episode recorder and the task registry (see the package docstring)."""

from __future__ import annotations

import json
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_REGISTRY: dict[str, type["EpisodeRecorder"]] = {}


def register(task_name: str):
    """Class decorator: the recorder of `task_name`."""

    def wrap(cls):
        _REGISTRY[task_name] = cls
        return cls

    return wrap


def make_recorder(task_name: str, task, debug_root: Path) -> "EpisodeRecorder":
    """The recorder of `task_name` (the generic one for unregistered tasks) for the episode `task` is at."""
    return _REGISTRY.get(task_name, EpisodeRecorder)(task, Path(debug_root))


def pose7(pose) -> np.ndarray:
    """A UniVTAC `Pose` as `[x, y, z, qw, qx, qy, qz]`."""
    return np.asarray(pose.tolist(), dtype=np.float64)


def axis(pose, i: int) -> np.ndarray:
    """Axis `i` (0 x, 1 y, 2 z) of the frame of `pose`."""
    return np.asarray(pose.to_transformation_matrix())[:3, i]


def yaw(pose) -> float:
    """Rotation of the frame of `pose` about its parent z axis, rad."""
    m = np.asarray(pose.to_transformation_matrix())
    return float(np.arctan2(m[1, 0], m[0, 0]))


def _numeric(value) -> np.ndarray:
    try:
        import torch

        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(value, dtype=np.float64)


class EpisodeRecorder:
    """
    Records one eval episode. Subclasses add the task: `episode_constants` (once, at the first step) and
    `task_state` (every step), both dicts of numbers / arrays read from the task, never changing it (no calls of
    the task's check_* methods, which write metadata, nor of getters that render).
    """

    def __init__(self, task, debug_root: Path):
        self.seed = int(task.cfg.seed)
        self.debug_root = debug_root
        self.dir = debug_root / str(self.seed)
        self.steps: dict[str, list] = defaultdict(list)
        self.model: dict[str, list] = defaultdict(list)
        self._last_state: dict[str, np.ndarray] = {}
        self._warned: set[str] = set()
        self.final_state: dict[str, Any] = {}  # the ground truth after the latest executed action (`record_after`)
        self.constants = self._safe("episode_constants", self.episode_constants, task) or {}

    # --- to override ---------------------------------------------------------------------------------------

    def episode_constants(self, task) -> dict[str, Any]:
        return {}

    def task_state(self, task) -> dict[str, Any]:
        return {}

    # --- recording -----------------------------------------------------------------------------------------

    def _safe(self, what: str, fn, *args):
        try:
            return fn(*args)
        except Exception as exc:  # noqa: BLE001 (debugging must never break the eval)
            if what not in self._warned:
                self._warned.add(what)
                warnings.warn(f"[debug] {type(self).__name__}.{what} failed, recorded as NaN: {exc!r}", stacklevel=2)
            return None

    @staticmethod
    def _observation_state(observation: dict) -> dict[str, np.ndarray]:
        """The proprioception and touch the policy got (the min depth of each tactile sensor's depth map, mm)."""
        out = {
            "joint": _numeric(observation["embodiment"]["joint"]).reshape(-1),
            "ee": _numeric(observation["embodiment"]["ee"]).reshape(-1),
        }
        tactile = observation.get("tactile", {})
        depths = [float(_numeric(t["depth"]).min()) for _, t in sorted(tactile.items()) if "depth" in t]
        if depths:
            out["tactile_min_depth"] = np.asarray(depths)
        return out

    def record(self, task, observation: dict, action, model_debug: dict | None = None) -> None:
        """One policy step: the observation the policy acted on, its action, the ground truth at that moment."""
        step = int(task.take_action_cnt)
        row = {"step": np.asarray(step), "sim_step": np.asarray(int(task.step_count)), "action": _numeric(action).reshape(-1)}
        row.update(self._safe("observation", self._observation_state, observation) or {})
        state = self._safe("task_state", self.task_state, task)
        if state is None:  # keep the columns rectangular
            state = {k: np.full_like(v, np.nan) for k, v in self._last_state.items()}
        state = {k: _numeric(v) for k, v in state.items()}
        self._last_state = state
        row.update(state)
        for k, v in row.items():
            self.steps[k].append(v)
        for k, v in (model_debug or {}).items():
            self.model[k].append(np.asarray(v))
            self.model[f"{k}_step"].append(step)

    def record_after(self, task) -> None:
        """The ground truth after the action of the step was executed (and the success check ran). Each call replaces
        the previous one, so at the end of the episode it is the state after the last action, which no `record` row
        holds (rows are taken before their action); written to episode.json as `final_state`."""
        state = self._safe("task_state", self.task_state, task)
        if state is not None:
            self.final_state = {"step": int(task.take_action_cnt), "sim_step": int(task.step_count),
                                "eval_success": bool(getattr(task, "eval_success", False)),
                                **{k: _numeric(v) for k, v in state.items()}}

    def finish(self, episode_metadata: dict | None) -> Path:
        """Write the episode to `<debug_root>/<seed>_<result>/` (the result from the eval's metadata.json).

        The folder may already hold the episode video (`results/<seed>_<result>/video.mp4`), so only this recorder's
        own files are replaced, the folder is kept."""
        meta = episode_metadata or {}
        result = str(meta.get("result", "unfinished"))
        out = self.debug_root / f"{self.seed}_{result}"
        out.mkdir(parents=True, exist_ok=True)
        for name in ("steps.npz", "model.npz", "episode.json"):
            (out / name).unlink(missing_ok=True)
        np.savez_compressed(out / "steps.npz", **{k: np.stack(v) for k, v in self.steps.items() if _stackable(v)})
        if self.model:
            np.savez_compressed(out / "model.npz", **{k: np.stack(v) for k, v in self.model.items() if _stackable(v)})
        info = {"seed": self.seed, "result": result, "recorder": type(self).__name__, "num_steps": len(self.steps.get("step", [])),
                "eval_metadata": meta, "constants": _jsonable(self.constants), "final_state": _jsonable(self.final_state)}
        (out / "episode.json").write_text(json.dumps(info, indent=2, default=_jsonable))
        return out


def _stackable(values: list) -> bool:
    return bool(values) and len({np.shape(v) for v in values}) == 1


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value
