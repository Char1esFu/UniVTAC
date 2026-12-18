"""Tactile prediction error over an episode, from the debug records of a Cosmos3 evaluation.

At every inference step s the model predicts the tactile latents at s + offset (offsets 5, 10, ..., 30 by default).
When the rollout reaches t = s + offset, the observed latent at t is compared with that prediction:
    error(t) = MSE(pred(s -> t), obs(t))   (target encoder latent, mean over the latent channels and the sensors)
One line per offset, x = t (executed actions; one action is one physics step, 1/120 s), y = error(t).
Written as `tactile_error.png` next to `model.npz` in `results/<seed>_<result>/` (older runs: `debug/<seed>_<result>/`).

The deploy draws it at the end of every episode with `cosmos3_debug` on. For earlier runs, from the UniVTAC root:

    python policy/cosmos3/tac_latent_err_plt.py eval_result/cosmos3/<task>/deploy/<run name>/<date> [--offsets 5,10,15,20,25,30]

--offsets: the future frame offsets of the model (in the deploy they come from the checkpoint config).
"""

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_OFFSETS = (5, 10, 15, 20, 25, 30)


def model_offsets(ckpt_dir: Path) -> list[int]:
    """The future tactile offsets of a checkpoint: `tactile_future_offsets`, else stride x 1..steps."""
    cfg = json.loads((Path(ckpt_dir) / "config.json").read_text())
    if cfg.get("tactile_future_offsets"):
        return [int(o) for o in cfg["tactile_future_offsets"]]
    stride, steps = cfg.get("tactile_future_stride"), cfg.get("tactile_future_steps")
    return [stride * (k + 1) for k in range(steps)] if stride and steps else list(DEFAULT_OFFSETS)


def episode_errors(model_npz: Path, offsets: list[int]) -> dict[int, tuple[np.ndarray, np.ndarray]] | None:
    """Per offset: the steps t with an observation and the prediction error there; None without tactile predictions."""
    m = np.load(model_npz)
    if "pred_tactile" not in m.files or "obs_tactile" not in m.files:
        return None
    pred = m["pred_tactile"]  # [inferences, 1 + future frames, sensors, latent]
    if pred.shape[1] - 1 != len(offsets):
        raise ValueError(f"{model_npz}: {pred.shape[1] - 1} future frames, but {len(offsets)} offsets")
    obs = dict(zip(m["obs_tactile_step"].tolist(), m["obs_tactile"].astype(np.float32)))
    out = {}
    for k, offset in enumerate(offsets):
        ts, es = [], []
        for i, s in enumerate(m["pred_tactile_step"].tolist()):
            t = s + offset
            if t in obs:
                ts.append(t)
                es.append(float(((pred[i, k + 1].astype(np.float32) - obs[t]) ** 2).mean()))
        out[offset] = (np.asarray(ts), np.asarray(es))
    return out


def plot_episode(episode_dir: Path, offsets: list[int]) -> Path | None:
    """Draw `tactile_error.png` of one `results/<seed>_<result>/` (or `debug/...`) directory; None without tactile predictions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episode_dir = Path(episode_dir)
    errors = episode_errors(episode_dir / "model.npz", offsets)
    if errors is None:
        return None
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(offsets)))
    for color, (offset, (ts, es)) in zip(colors, errors.items()):
        ax.plot(ts, es, marker=".", markersize=3, linewidth=1, color=color, label=f"+{offset}")
    ax.set_xlabel("step t (executed actions, 1/120 s each)")
    ax.set_ylabel("MSE(pred(t - offset -> t), obs(t))")
    ax.set_title(f"{episode_dir.parents[2].name}  {episode_dir.name}: tactile latent prediction error", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(title="offset", fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    path = episode_dir / "tactile_error.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="eval run dir (<task>/deploy/<run name>/<date>) or one results/<seed>_<result> dir")
    parser.add_argument("--offsets", default=",".join(map(str, DEFAULT_OFFSETS)), help="future frame offsets")
    args = parser.parse_args()
    offsets = [int(x) for x in args.offsets.split(",")]
    run = Path(args.run)
    episodes = [run] if (run / "model.npz").exists() else sorted(p.parent for p in [*run.glob("results/*/model.npz"), *run.glob("debug/*/model.npz")])
    if not episodes:
        parser.error(f"no results/*/model.npz (or debug/*/model.npz) under {run}")
    drawn, skipped = 0, []
    for e in episodes:
        try:
            drawn += plot_episode(e, offsets) is not None
        except ValueError as exc:  # recorded future frames do not match the offsets
            skipped.append(str(exc))
    print(f"{drawn}/{len(episodes)} episodes drawn (tactile_error.png in each <seed>_<result>/)"
          + (f"; {len(skipped)} skipped, e.g. {skipped[0]}" if skipped else ""))


if __name__ == "__main__":
    main()
