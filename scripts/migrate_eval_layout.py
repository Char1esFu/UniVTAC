"""Move eval runs to the per-episode layout of `episode_dirs: true`.

    <run>/video/<seed>_<result>.mp4      -> <run>/results/<seed>_<result>/video.mp4
    <run>/debug/<seed>_<result>/<file>   -> <run>/results/<seed>_<result>/<file>

A run is a dated eval directory, eval_result/<policy>/<task>/<deploy>/<setting>/<date>/ (the one with metadata.json).
Files are renamed, never copied, and nothing is overwritten: an existing target is reported and left alone. Videos
without a result in their name (an episode that never finished) stay in video/. Empty video/ and debug/ are removed.

    python scripts/migrate_eval_layout.py eval_result/cosmos3                 # print the plan
    python scripts/migrate_eval_layout.py eval_result/cosmos3 --apply         # move
    python scripts/migrate_eval_layout.py eval_result/cosmos3 --exclude <run dir> ...   # skip runs still evaluating
"""

import argparse
import re
from pathlib import Path

EPISODE = re.compile(r"^\d+_[A-Za-z]+$")  # <seed>_<result>


def plan_run(run: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    """The (source, target) moves of one run and the problems found."""
    moves, problems = [], []
    video = run / "video"
    if video.is_dir():
        for f in sorted(video.iterdir()):
            if f.suffix == ".mp4" and EPISODE.match(f.stem):
                moves.append((f, run / "results" / f.stem / "video.mp4"))
            else:
                problems.append(f"left in place (no result in the name): {f}")
    debug = run / "debug"
    if debug.is_dir():
        for ep in sorted(debug.iterdir()):
            if not (ep.is_dir() and EPISODE.match(ep.name)):
                problems.append(f"left in place (not an episode folder): {ep}")
                continue
            for f in sorted(ep.iterdir()):
                moves.append((f, run / "results" / ep.name / f.name))
    for src, dst in moves:
        if dst.exists():
            problems.append(f"target exists, not moved: {src} -> {dst}")
    return [(s, d) for s, d in moves if not d.exists()], problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="e.g. eval_result/cosmos3")
    parser.add_argument("--apply", action="store_true", help="move the files (default: only print the plan)")
    parser.add_argument("--exclude", type=Path, nargs="*", default=[], help="run dirs to skip (still evaluating)")
    args = parser.parse_args()

    excluded = {p.resolve() for p in args.exclude}
    runs = sorted(m.parent for m in args.root.rglob("metadata.json") if not m.parent.name.startswith("_"))
    total_moves, total_problems = 0, []
    for run in runs:
        if run.resolve() in excluded:
            print(f"[skip] {run} (excluded)")
            continue
        moves, problems = plan_run(run)
        total_problems += problems
        if not moves:
            continue
        episodes = len({d.parent for _, d in moves})
        print(f"[{'move' if args.apply else 'plan'}] {run}: {len(moves)} files, {episodes} episodes")
        total_moves += len(moves)
        if args.apply:
            for src, dst in moves:
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dst)
            for sub in ("debug", "video"):
                d = run / sub
                if d.is_dir():
                    for ep in sorted(d.iterdir(), reverse=True):
                        if ep.is_dir() and not any(ep.iterdir()):
                            ep.rmdir()
                    if not any(d.iterdir()):
                        d.rmdir()
    for p in total_problems:
        print(f"[note] {p}")
    print(f"{'moved' if args.apply else 'would move'} {total_moves} files in {len(runs)} runs, {len(total_problems)} notes")


if __name__ == "__main__":
    main()
