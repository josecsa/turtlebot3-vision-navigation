"""colour-nav evaluate --runs 10 --minutes 10 --out results
colour-nav animate --minutes 3 --out docs/demo.gif"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from colour_nav.controller import Controller
from colour_nav.safety import Avoidance
from colour_nav.sim import BGR, HALF, TILES, Simulation

VARIANTS = {
    "final": lambda seed: Controller(seed=seed),
    "no hysteresis": lambda seed: Controller(seed=seed, avoidance=Avoidance(clear_distance=0.45)),
    "no resync after avoiding": lambda seed: Controller(seed=seed, resync_after_avoidance=False),
}


def _start(seed: int):
    rng = np.random.default_rng(1000 + seed)
    return float(rng.uniform(-2.5, 2.5)), float(rng.uniform(-2.5, 2.5)), float(rng.uniform(-np.pi, np.pi))


def evaluate(runs: int, minutes: float, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, make in VARIANTS.items():
        res = []
        for seed in range(runs):
            r = Simulation(seconds=60 * minutes, start=_start(seed), controller=make(seed)).run()
            res.append({"collisions": r.collisions, "min_clearance_m": r.min_clearance,
                        "tiles_visited": r.tiles_visited, "avoiding_pct": 100 * float(r.avoiding.mean()),
                        "colours_seen": len({c for c in r.colour if c is not None})})  # fmt: skip
            print(name, seed, res[-1])
        rows[name] = res
    (out / "evaluation.json").write_text(json.dumps(rows, indent=2))
    lines = [
        f"{runs} runs x {minutes:g} min each from random start poses (mean ± std; collisions summed).",
        "",
        "| Controller | Collisions | Min clearance (m) | Tiles visited (of 9) | Colours seen (of 6) "
        "| Time avoiding (%) |",
        "|---|---|---|---|---|---|",
    ]
    for name, res in rows.items():

        def ms(key, fmt="{:.2f}", res=res):
            v = [x[key] for x in res]
            return f"{fmt.format(np.mean(v))} ± {fmt.format(np.std(v))}"

        coll = sum(x["collisions"] for x in res)
        lines.append(f"| {name} | {coll} | {ms('min_clearance_m')} | {ms('tiles_visited', '{:.1f}')} | "
                     f"{ms('colours_seen', '{:.1f}')} | {ms('avoiding_pct', '{:.0f}')} |")  # fmt: skip
    (out / "evaluation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def animate(minutes: float, out: Path, seed: int = 3, fps: int = 10, speedup: int = 12) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    r = Simulation(seconds=60 * minutes, start=_start(seed), controller=Controller(seed=seed)).run()
    step = max(1, int(5 * speedup / fps))  # control runs at 5 Hz
    with tempfile.TemporaryDirectory() as tmp:
        fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=100)
        for k, i in enumerate(range(0, len(r.xy), step)):
            ax.clear()
            for (cx, cy), colour in TILES.items():
                b, g, rr = BGR[colour]
                ax.add_patch(
                    Rectangle((cx - 1, cy - 1), 2, 2, color=(rr / 255, g / 255, b / 255), alpha=0.55)
                )
            ax.add_patch(Rectangle((-HALF, -HALF), 2 * HALF, 2 * HALF, fill=False, lw=3, color="black"))
            ax.plot(r.xy[: i + 1, 0], r.xy[: i + 1, 1], color="black", lw=0.8)
            x, y = r.xy[i]
            ax.add_patch(Circle((x, y), 0.2, color="red" if r.avoiding[i] else "white", ec="black", zorder=3))
            ax.plot(
                [x, x + 0.25 * np.cos(r.yaw[i])], [y, y + 0.25 * np.sin(r.yaw[i])], color="black", zorder=4
            )
            label = r.colour[i].name.lower() if r.colour[i] is not None else "-"
            ax.set_title(f"t = {i / 5:5.0f} s   behaviour: {label}", fontsize=9, family="monospace")
            ax.set_xlim(-HALF - 0.1, HALF + 0.1)
            ax.set_ylim(-HALF - 0.1, HALF + 0.1)
            ax.set_aspect("equal")
            ax.axis("off")
            fig.savefig(f"{tmp}/f{k:05d}.png")
        plt.close(fig)
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", f"{tmp}/f%05d.png", "-vf",
             "split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none", str(out)],
            check=True,
        )  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="colour-nav")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate", help="random-start runs of the final controller and two ablations")
    e.add_argument("--runs", type=int, default=10)
    e.add_argument("--minutes", type=float, default=10)
    e.add_argument("--out", default="results")
    a = sub.add_parser("animate", help="top-down GIF of one run")
    a.add_argument("--minutes", type=float, default=3)
    a.add_argument("--out", default="docs/demo.gif")
    args = p.parse_args(argv)
    if args.cmd == "evaluate":
        evaluate(args.runs, args.minutes, Path(args.out))
    else:
        animate(args.minutes, Path(args.out))


if __name__ == "__main__":
    main()
