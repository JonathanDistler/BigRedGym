"""Continue two matched PPO runs from the same handstand checkpoint."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=4110)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-project", default="go2-handstand")
    args = parser.parse_args()
    if min(args.iterations, args.num_envs) < 1:
        parser.error("Iterations and environment count must be positive")
    repo = Path(__file__).resolve().parents[1]
    runs = repo / "logs" / "go2handstand"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    source = runs / f"capture_ab_source_{stamp}"
    summary = repo / "capture-comparisons" / stamp
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    iteration = int(saved["iter"])
    source.mkdir(parents=True)
    filename = f"model_{iteration}.pt"
    shutil.copy2(args.checkpoint, source / filename)

    def evaluate(path, label):
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.evaluate_handstand_capture",
                str(path),
                "--output",
                str(summary / f"{label}.json"),
            ],
            cwd=repo,
            check=True,
        )

    evaluate(source / filename, "starting_checkpoint")
    wandb_args = (
        ["--wandb_entity", args.wandb_entity, "--wandb_project", args.wandb_project]
        if args.wandb_entity
        else ["--disable_wandb"]
    )
    for label, flags in (
        ("baseline", []),
        ("stabilization", ["--handstand-capture-reward"]),
    ):
        run_name = f"capture_ab_{stamp}_{label}"
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.train",
                "--task",
                "go2handstand",
                "--handstand-four-foot",
                "--device",
                "cuda:0",
                "--backend",
                "mujoco",
                "--headless",
                "--num_envs",
                str(args.num_envs),
                "--max_iterations",
                str(args.iterations),
                "--seed",
                str(args.seed),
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
                *flags,
            ],
            cwd=repo,
            check=True,
        )
        final = f"model_{iteration + args.iterations}.pt"
        checkpoint = next(runs.glob(f"*_{run_name}/{final}"))
        evaluate(checkpoint, label)
        print(f"{label} run: {checkpoint.parent}", flush=True)
    print(f"Comparison reports: {summary}", flush=True)


if __name__ == "__main__":
    main()
