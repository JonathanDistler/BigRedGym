"""Rank standing-start handstand checkpoints and continue the stronger profile."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch


def rank(report):
    return (
        report["holds_at_least_half_second"],
        report["median_hold_s"],
        report["mean_hold_s"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--stabilization", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-project", default="go2-handstand")
    args = parser.parse_args()
    if min(args.iterations, args.num_envs) < 1:
        parser.error("Iterations and environment count must be positive")
    repo = Path(__file__).resolve().parents[1]
    runs = repo / "logs" / "go2handstand"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    reports = repo / "capture-comparisons" / f"continuation_{stamp}"
    entries = [
        ("baseline", args.baseline.resolve()),
        ("stabilization", args.stabilization.resolve()),
    ]

    def evaluate(checkpoint, name, extra=()):
        output = reports / f"{name}.json"
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.evaluate_handstand_capture",
                str(checkpoint),
                "--output",
                str(output),
                *extra,
            ],
            cwd=repo,
            check=True,
        )
        return json.loads(output.read_text())["summary"]

    scores = {label: evaluate(path, label) for label, path in entries}
    # The stabilization input is the provisional lead if the ranking ties.
    winner, starting_checkpoint = max(
        entries, key=lambda entry: (rank(scores[entry[0]]), entry[0] == "stabilization")
    )
    saved = torch.load(starting_checkpoint, map_location="cpu", weights_only=True)
    iteration = int(saved["iter"])
    source = runs / f"capture_continuation_source_{stamp}"
    source.mkdir(parents=True)
    shutil.copy2(starting_checkpoint, source / f"model_{iteration}.pt")
    run_name = f"capture_continue_{stamp}_{winner}"
    device = "cuda:0"
    flags = ["--handstand-capture-reward"] if winner == "stabilization" else []
    wandb_args = (
        ["--wandb_entity", args.wandb_entity, "--wandb_project", args.wandb_project]
        if args.wandb_entity
        else ["--disable_wandb"]
    )
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "scripts.train",
            "--task",
            "go2handstand",
            "--handstand-four-foot",
            *flags,
            "--device",
            device,
            "--backend",
            "mujoco",
            "--headless",
            "--num_envs",
            str(args.num_envs),
            "--max_iterations",
            str(args.iterations),
            "--seed",
            "4110",
            "--save_interval",
            "100",
            "--run_name",
            run_name,
            "--resume",
            "--load_run",
            source.name,
            "--checkpoint",
            str(iteration),
            *wandb_args,
        ],
        cwd=repo,
        check=True,
    )
    run = next(runs.glob(f"*_{run_name}"))
    best_path = starting_checkpoint
    best_score = scores[winner]
    for path in sorted(
        run.glob("model_*.pt"),
        key=lambda p: int(p.stem.removeprefix("model_")),
    ):
        if int(path.stem.removeprefix("model_")) <= iteration:
            continue
        score = evaluate(path, path.stem)
        scores[path.stem] = score
        if rank(score) > rank(best_score):
            best_path, best_score = path, score

    sweep = {}
    if best_score["holds_at_least_half_second"] >= 3:
        for speed in (0.05, 0.10, 0.15):
            label = f"push_{speed:.2f}_m_s"
            sweep[label] = evaluate(best_path, label, ("--push-speed", str(speed)))
    result = {
        "continued_profile": winner,
        "starting_checkpoint": str(starting_checkpoint),
        "best_checkpoint": str(best_path),
        "scores": scores,
        "best_score": best_score,
        "disturbance_sweep": sweep,
    }
    output = reports / "summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Selected checkpoint: {best_path}\nSummary: {output}", flush=True)


if __name__ == "__main__":
    main()
