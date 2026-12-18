"""Local viewer of UniVTAC evaluation results: video, debug records and tactile prediction error, in sync.

    ~/proj/cosmos3-wam/.venv/bin/python scripts/eval_viewer/server.py            # http://127.0.0.1:8765
    python scripts/eval_viewer/server.py --port 8765 --root eval_result --host 127.0.0.1

Any Python with numpy. From another machine: ssh -L 8765:127.0.0.1:8765 <workstation>, then open
http://127.0.0.1:8765. Nothing is precomputed: runs are found from their metadata.json on every page load and the
npz files of an episode are read when it is opened, so new evaluations show up on reload.

Run = eval_result/<policy>/<task>/<deploy>/<setting>/<date>/ (holds metadata.json). Episode files are read from
results/<seed>_<result>/ (video.mp4, episode.json, steps.npz, model.npz, tactile_error.png) or, for older runs, from
video/<seed>_<result>.mp4 and debug/<seed>_<result>/.
"""

import argparse
import base64
import json
import math
import mimetypes
import re
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
UNIVTAC = HERE.parent.parent
VIDEO_FREQUENCY = 2  # task_config: a video frame every 2 executed steps (with an even sim step)
DEFAULT_OFFSETS = {6: [5, 10, 15, 20, 25, 30]}  # future frames -> offsets, when the checkpoint config is not found

# --- Franka Panda geometry for the 3D view ----------------------------------------------------------------------
# Modified DH (Craig) of the 7 arm joints, then the flange 0.107 m along z. Checked against the recorded `ee`
# (flange position, error 0). Gripper centre = flange + 0.131 m along z, rotated -45 deg about z (calibrated from
# bottle_pose and bottle_in_gripper of lift_bottle, identical at every step).
PANDA_DH = [(0, 0.333, 0), (0, 0, -math.pi / 2), (0, 0.316, math.pi / 2), (0.0825, 0, math.pi / 2),
            (-0.0825, 0.384, -math.pi / 2), (0, 0, math.pi / 2), (0.088, 0, math.pi / 2)]
FLANGE_D, TCP_D, TCP_YAW = 0.107, 0.131, -math.pi / 4


# Object shapes for the 3D view: bounding boxes of the USD assets in their own frame (metres, scale 1, read with
# pxr), "cyl" = axis of a cylinder. Keys: pose fields of steps.npz / constants of episode.json, per task.
_BOX = {"Bottle": ([-0.15, -0.025, -0.025], [0, 0.025, 0.025], 0), "Wall": ([-0.05, -0.2, 0], [0.05, 0.2, 0.4], None),
        "BottleLift": ([-0.025, -0.025, 0], [0.025, 0.025, 0.15], 2), "Shelf": ([-0.25, -0.25, 0], [0.25, 0.25, 0.5], None),
        "Key": ([-0.01, -0.005, -0.0528], [0.0127, 0.005, 0.01], None), "KeySlot": ([-0.05, -0.05, 0], [0.05, 0.05, 0.055], None),
        "TestTube": ([-0.01, -0.01, 0], [0.01, 0.01, 0.13], 2),
        **{f"Can_d{d}cm": ([-0.08, -d / 200, -d / 200], [0, d / 200, d / 200], 0) for d in (4, 5, 6)}}
TASK_SHAPES = {"lift_bottle": {"bottle_pose": "Bottle", "bottle_start_pose": "Bottle", "wall_pose": "Wall"},
               "put_bottle_in_shelf": {"bottle_pose": "BottleLift", "bottle_start_pose": "BottleLift", "shelf_pose": "Shelf"},
               "pull_out_key": {"key_pose": "Key", "key_start_pose": "Key", "slot_pose": "KeySlot", "slot_init_pose": "KeySlot"},
               "lift_can": {"can_pose": "Can", "can_start_pose": "Can"},
               "insert_tube": {"prism_pose": "TestTube", "prism_start_pose": "TestTube"},
               "insert_hole": {"prism_pose": "TestTube", "prism_start_pose": "TestTube"}}


def object_shape(task: str, key: str, constants: dict) -> dict | None:
    name = TASK_SHAPES.get(task, {}).get(key)
    if name == "Can":
        name = f"Can_d{constants.get('can_size')}cm"
    if name not in _BOX:
        return None
    lo, hi, cyl = _BOX[name]
    return {"name": name, "min": lo, "max": hi, "cyl": cyl}


def _dh(a, d, al, th):
    """[N] joint angles -> [N, 4, 4] modified-DH transforms"""
    ct, st, ca, sa = np.cos(th), np.sin(th), math.cos(al), math.sin(al)
    T = np.zeros(th.shape + (4, 4))
    T[..., 0, 0], T[..., 0, 1], T[..., 0, 3] = ct, -st, a
    T[..., 1, 0], T[..., 1, 1], T[..., 1, 2], T[..., 1, 3] = st * ca, ct * ca, -sa, -d * sa
    T[..., 2, 0], T[..., 2, 1], T[..., 2, 2], T[..., 2, 3] = st * sa, ct * sa, ca, d * ca
    T[..., 3, 3] = 1
    return T


def panda_fk(q: np.ndarray):
    """q [N, >=7] -> link origins [N, 9, 3] (base, joints 1-7 frames, flange) and gripper centre [N, 4, 4]"""
    q = np.asarray(q, dtype=np.float64)[:, :7]
    M = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    pts = [M[:, :3, 3].copy()]
    for j, (a, d, al) in enumerate(PANDA_DH):
        M = M @ _dh(a, d, al, q[:, j])
        pts.append(M[:, :3, 3].copy())
    M = M @ _dh(0, FLANGE_D, 0, np.zeros(len(q)))
    pts.append(M[:, :3, 3].copy())
    c, s_ = math.cos(TCP_YAW), math.sin(TCP_YAW)
    tcp = np.array([[c, -s_, 0, 0], [s_, c, 0, 0], [0, 0, 1, TCP_D], [0, 0, 0, 1]])
    return np.stack(pts[1:], 1), M @ tcp  # drop the duplicated base (DH frame 1 sits at z 0.333 over it)


def quat_wxyz_to_mat(p7: np.ndarray) -> np.ndarray:
    """[N, 7] (x, y, z, qw, qx, qy, qz) -> [N, 3, 3]"""
    w, x, y, z = (p7[:, 3 + i] for i in range(4))
    n = np.sqrt(w * w + x * x + y * y + z * z) + 1e-12
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _world_poses(fields: dict) -> list[str]:
    """per-step 7-d poses in the world frame (not the *_in_* relative ones)"""
    return [k for k, a in fields.items() if a.ndim == 2 and a.shape[1] == 7 and k.endswith("_pose") and "_in_" not in k]



def _round(a, digits: int = 5):
    """A list of floats with `digits` significant digits (None for NaN/inf), for small JSON."""
    out = []
    for v in np.asarray(a, dtype=np.float64).reshape(-1).tolist():
        out.append(None if not math.isfinite(v) else float(f"{v:.{digits}g}"))
    return out


class Store:
    def __init__(self, root: Path):
        self.root = root.resolve()

    # --- paths -------------------------------------------------------------------------------------------------

    def resolve(self, rel: str) -> Path:
        """A path under the root, or ValueError (no escaping the root)."""
        p = (self.root / unquote(rel)).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(rel)
        return p

    def rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.root).as_posix()

    # --- runs and episodes -------------------------------------------------------------------------------------

    def runs(self) -> list[dict]:
        out = []
        for meta in self.root.glob("*/*/*/*/*/metadata.json"):
            run = meta.parent
            parts = run.relative_to(self.root).parts
            if any(p.startswith("_") for p in parts):
                continue
            try:
                m = json.loads(meta.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            n = len(m)
            succ = sum(1 for v in m.values() if isinstance(v, dict) and v.get("result") == "success")
            out.append({"path": self.rel(run), "policy": parts[0], "task": parts[1], "deploy": parts[2],
                        "setting": parts[3], "date": parts[4], "episodes": n, "success": succ,
                        "has_results": (run / "results").is_dir()})
        out.sort(key=lambda r: (r["policy"], r["task"], r["setting"], r["date"]))
        return out

    def episode_files(self, run: Path, ep: str) -> dict:
        """Paths of an episode's files that exist, new layout first."""
        new = run / "results" / ep
        files = {}
        for name in ("video.mp4", "episode.json", "steps.npz", "model.npz", "tactile_error.png"):
            for p in (new / name, run / "debug" / ep / name):
                if p.exists():
                    files[name] = p
                    break
        if "video.mp4" not in files and (run / "video" / f"{ep}.mp4").exists():
            files["video.mp4"] = run / "video" / f"{ep}.mp4"
        return files

    def episodes(self, run_rel: str) -> list[dict]:
        run = self.resolve(run_rel)
        meta = json.loads((run / "metadata.json").read_text())
        out = []
        for seed, v in meta.items():
            if not isinstance(v, dict):
                continue
            ep = f"{seed}_{v.get('result', 'unknown')}"
            files = self.episode_files(run, ep)
            reason = {k: v[k] for k in v if k not in ("result", "cost_step", "cost_time", "grasp_noise")}
            actions = None  # policy actions (debug records); cost_step counts simulation steps incl. the pre-move
            if "episode.json" in files:
                try:
                    actions = json.loads(files["episode.json"].read_text()).get("num_steps")
                except (OSError, ValueError):
                    pass
            out.append({"ep": ep, "seed": seed, "result": v.get("result"), "cost_step": v.get("cost_step"), "actions": actions,
                        "early_stop": bool(v.get("early_stop")), "info": reason,
                        "video": self.rel(files["video.mp4"]) if "video.mp4" in files else None,
                        "debug": "steps.npz" in files})
        out.sort(key=lambda e: int(e["seed"]) if str(e["seed"]).isdigit() else 0)
        return out

    # --- 3D geometry ---------------------------------------------------------------------------------------------

    @staticmethod
    def geometry(s, constants: dict, task: str = "") -> dict | None:
        """Arm links and gripper centre per step (Panda FK of `joint`), world-frame object poses, constant poses."""
        if "joint" not in s.files or s["joint"].shape[1] < 7:
            return None
        q = s["joint"].astype(np.float64)
        links, tcp = panda_fk(q)
        r = lambda a: np.round(a, 4).tolist()
        out = {"links": r(links.reshape(len(q), -1)), "tcp": r(tcp[:, :3, 3]), "tcp_rot": r(tcp[:, :3, :3].reshape(len(q), 9)),
               "fingers": r(q[:, 7:9]) if q.shape[1] >= 9 else None, "objects": {}, "constants": {}}
        fields = {k: np.asarray(s[k], dtype=np.float64) for k in s.files}
        for k in _world_poses(fields):
            a = fields[k]
            out["objects"][k] = {"p": r(a[:, :3]), "rot": r(quat_wxyz_to_mat(a).reshape(len(a), 9)),
                                 "shape": object_shape(task, k, constants)}
        for k, v in constants.items():
            if isinstance(v, list) and len(v) == 7 and all(isinstance(x, (int, float)) for x in v):
                a = np.asarray([v], dtype=np.float64)
                out["constants"][k] = {"p": r(a[0, :3]), "rot": r(quat_wxyz_to_mat(a)[0].reshape(9)),
                                       "shape": object_shape(task, k, constants)}
        return out

    def trajs(self, run_rel: str, stride: int = 2) -> list[dict]:
        """Gripper-centre and object paths of every episode of a run (every `stride`-th step), for overlays."""
        run = self.resolve(run_rel)
        out = []
        for e in self.episodes(run_rel):
            files = self.episode_files(run, e["ep"])
            if "steps.npz" not in files:
                continue
            s = np.load(files["steps.npz"])
            if "joint" not in s.files or s["joint"].shape[1] < 7:
                continue
            idx = np.arange(0, len(s["step"]), stride)
            if idx[-1] != len(s["step"]) - 1:
                idx = np.append(idx, len(s["step"]) - 1)
            _, tcp = panda_fk(s["joint"][idx])
            fields = {k: np.asarray(s[k]) for k in s.files}
            objs = {k: np.round(fields[k][idx, :3], 4).tolist() for k in _world_poses(fields)}
            out.append({"ep": e["ep"], "seed": e["seed"], "result": e["result"], "steps": s["step"][idx].astype(int).tolist(),
                        "tcp": np.round(tcp[:, :3, 3], 4).tolist(), "objects": objs})
        return out

    # --- one episode -------------------------------------------------------------------------------------------

    @lru_cache(maxsize=64)
    def _run_config(self, run: Path) -> dict:
        """train_config_name, ckpt and checkpoint root of the deploy, from the eval log."""
        cfg = {}
        log = run / "log.log"
        if log.exists():
            with log.open(errors="replace") as f:
                head = f.read(200_000)
            for key in ("train_config_name", "ckpt", "cosmos3_ckpt_root"):
                m = re.search(rf'"{key}": "([^"]*)"', head)
                if m:
                    cfg[key] = m.group(1)
        return cfg

    def offsets(self, run: Path, task: str, n_future: int) -> tuple[list[int], str]:
        """Future tactile offsets of the run's checkpoint (config.json), else a guess from their number."""
        cfg = self._run_config(run)
        if "train_config_name" in cfg:
            root = Path(cfg.get("cosmos3_ckpt_root", "~/proj/cosmos3-wam/ckpt")).expanduser()
            base = root / f"{task}_{cfg['train_config_name']}"
            ck = cfg.get("ckpt")
            cands = []
            if ck:
                step, _, ema = ck.partition("-")
                cands.append(base / (f"{int(step):06d}-{ema}" if ema else f"{int(step):06d}"))
            cands += [base, *sorted(base.glob("*/"))]
            for c in cands:
                p = c / "config.json"
                if p.exists():
                    try:
                        c_ = json.loads(p.read_text())
                    except json.JSONDecodeError:
                        continue
                    if c_.get("tactile_future_offsets"):
                        offs = [int(o) for o in c_["tactile_future_offsets"]]
                    elif c_.get("tactile_future_stride") and c_.get("tactile_future_steps"):
                        offs = [c_["tactile_future_stride"] * (k + 1) for k in range(c_["tactile_future_steps"])]
                    else:
                        continue
                    if len(offs) == n_future:
                        return offs, f"checkpoint config {self.rel(p) if self.root in p.parents else p}"
        if n_future in DEFAULT_OFFSETS:
            return DEFAULT_OFFSETS[n_future], "guessed from the number of future frames"
        return list(range(1, n_future + 1)), "guessed (1..n)"

    def episode(self, run_rel: str, ep: str) -> dict:
        run = self.resolve(run_rel)
        task = run.relative_to(self.root).parts[1]
        files = self.episode_files(run, ep)
        out = {"ep": ep, "video": self.rel(files["video.mp4"]) if "video.mp4" in files else None,
               "png": self.rel(files["tactile_error.png"]) if "tactile_error.png" in files else None,
               "video_frequency": VIDEO_FREQUENCY}
        if "episode.json" in files:
            out["episode"] = json.loads(files["episode.json"].read_text())
        if "steps.npz" in files:
            s = np.load(files["steps.npz"])
            steps = s["step"].astype(int)
            out["steps"] = steps.tolist()
            if "sim_step" in s.files:
                sim = s["sim_step"].astype(int)
                # a frame is written after every executed step whose sim step is even
                out["frame_steps"] = [int(st) for st, ss in zip(steps, sim) if ss % VIDEO_FREQUENCY == 0]
            fields = {}
            for k in s.files:
                if k in ("step", "sim_step"):
                    continue
                a = np.asarray(s[k], dtype=np.float64)
                if a.ndim == 1:
                    fields[k] = [_round(a)]
                elif a.ndim == 2 and a.shape[1] <= 16:
                    fields[k] = [_round(a[:, j]) for j in range(a.shape[1])]
            out["fields"] = fields
            out["geom"] = self.geometry(s, out.get("episode", {}).get("constants", {}), task)
        if "model.npz" in files:
            m = np.load(files["model.npz"])
            if "pred_tactile" in m.files and "obs_tactile" in m.files:
                pred = m["pred_tactile"].astype(np.float32)  # [inferences, 1 + future, sensors, latent]
                obs_steps = m["obs_tactile_step"].astype(int).tolist()
                obs = dict(zip(obs_steps, m["obs_tactile"].astype(np.float32)))
                inf_steps = m["pred_tactile_step"].astype(int).tolist()
                offsets, source = self.offsets(run, task, pred.shape[1] - 1)
                pred_err, keep_err = [], []
                for k, off in enumerate(offsets):
                    pts, keep = [], []
                    for i, st in enumerate(inf_steps):
                        t = st + off
                        if t in obs:
                            pts.append([t, float(f"{((pred[i, k + 1] - obs[t]) ** 2).mean():.5g}"), st])
                            if st in obs:
                                keep.append([t, float(f"{((obs[st] - obs[t]) ** 2).mean():.5g}"), st])
                    pred_err.append(pts)
                    keep_err.append(keep)
                # per inference: error of the reconstructed current frame (offset 0)
                cur = [[st, float(f"{((pred[i, 0] - obs[st]) ** 2).mean():.5g}")] for i, st in enumerate(inf_steps) if st in obs]
                out["tactile"] = {"offsets": offsets, "offsets_source": source, "inference_steps": inf_steps,
                                  "pred_error": pred_err, "no_change_error": keep_err, "current_error": cur}
            if "chunk_step" in m.files:
                out["chunk_steps"] = m["chunk_step"].astype(int).tolist()
        return out


def _b64(a: np.ndarray) -> str:
    """float16 little-endian bytes, base64 (decoded in the page)."""
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f2").tobytes()).decode()


def latent_payload(store: "Store", run_rel: str, ep: str) -> dict:
    """Observed and predicted tactile latents of one episode, the dims ordered by their variance over the episode,
    colour scales and a 2-D PCA of the observed latents (both sensors concatenated) with every latent projected."""
    run = store.resolve(run_rel)
    task = run.relative_to(store.root).parts[1]
    files = store.episode_files(run, ep)
    if "model.npz" not in files:
        return {"error": "no model.npz"}
    m = np.load(files["model.npz"])
    if "pred_tactile" not in m.files or "obs_tactile" not in m.files:
        return {"error": "no tactile latents"}
    obs = m["obs_tactile"].astype(np.float32)  # [T, S, D]
    pred = m["pred_tactile"].astype(np.float32)  # [I, 1 + K, S, D]
    T, S, D = obs.shape
    offsets, _ = store.offsets(run, task, pred.shape[1] - 1)
    order = [np.argsort(-obs[:, k].var(axis=0)).tolist() for k in range(S)]  # most varying dims first
    obs_steps = m["obs_tactile_step"].astype(int).tolist()
    inf_steps = m["pred_tactile_step"].astype(int).tolist()
    at = {st: i for i, st in enumerate(obs_steps)}
    diffs = []
    for i, st in enumerate(inf_steps):
        for k, off in enumerate(offsets):
            if st + off in at:
                diffs.append(np.abs(pred[i, k + 1] - obs[at[st + off]]))
    value_lo = [float(np.percentile(obs[:, k], 1)) for k in range(S)]
    value_hi = [float(np.percentile(obs[:, k], 99)) for k in range(S)]
    diff_hi = [float(np.percentile(np.stack([d[k] for d in diffs]), 99)) if diffs else 1.0 for k in range(S)]
    flat = obs.reshape(T, S * D)
    mean = flat.mean(axis=0)
    _, sv, vt = np.linalg.svd(flat - mean, full_matrices=False)
    comps = vt[:2]
    explained = (sv[:2] ** 2 / max((sv ** 2).sum(), 1e-12)).tolist()
    proj = lambda a: ((a.reshape(-1, S * D) - mean) @ comps.T)
    return {"sensors": S, "dims": D, "offsets": offsets, "obs_steps": obs_steps, "inference_steps": inf_steps,
            "obs": _b64(obs), "pred": _b64(pred), "order": order,
            "value_range": [value_lo, value_hi], "diff_max": diff_hi,
            "pca": {"explained": explained, "obs": _round(proj(obs), 6), "pred": _round(proj(pred), 6)}}


class Handler(BaseHTTPRequestHandler):
    store: Store

    def log_message(self, fmt, *args):  # quiet
        pass

    def _json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path):
        """A file, with HTTP Range support (needed to seek in a video)."""
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        status = HTTPStatus.OK
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                else:  # suffix range
                    start = max(0, size - int(m.group(2)))
                end = min(end, size - 1)
                if start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                return self._file(HERE / "index.html")
            if url.path == "/api/runs":
                return self._json(self.store.runs())
            if url.path == "/api/episodes":
                return self._json(self.store.episodes(q["run"]))
            if url.path == "/api/episode":
                return self._json(self.store.episode(q["run"], q["ep"]))
            if url.path == "/api/trajs":
                return self._json(self.store.trajs(q["run"], int(q.get("stride", 2))))
            if url.path == "/api/latent":
                return self._json(latent_payload(self.store, q["run"], q["ep"]))
            if url.path.startswith("/files/"):
                p = self.store.resolve(url.path[len("/files/"):])
                if p.is_file():
                    return self._file(p)
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except (KeyError, ValueError, FileNotFoundError) as exc:
            self._json({"error": repr(exc)}, HTTPStatus.BAD_REQUEST)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=UNIVTAC / "eval_result")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    Handler.store = Store(args.root)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"eval viewer: http://{args.host}:{args.port}  (root {Handler.store.root})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
