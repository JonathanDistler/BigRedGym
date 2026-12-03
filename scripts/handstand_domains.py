"""Generate and replay a seeded Go2 handstand domain test set."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from scripts.evaluate_handstand_capture import evaluate, load_actor


def generate(seed, count, tilted_starts=False):
    rng = np.random.default_rng(seed)
    cases = []
    for case_id in range(count):
        cases.append(
            {
                "id": case_id,
                "stance_seed": int(rng.integers(1, 2**31)),
                "friction": float(rng.uniform(0.25, 1.35)),
                "kp_scale": float(rng.uniform(0.75, 1.25)),
                "kd_scale": float(rng.uniform(0.60, 1.40)),
                "sensor_noise": bool(rng.random() < 0.10),
                "push_speed_m_s": float(
                    rng.choice([0, 0, 0, -0.05, 0.05, -0.10, 0.10])
                ),
            }
        )
    if tilted_starts:
        for case in cases:
            case["tilted_start"] = True
    return {"schema": 1, "seed": seed, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--seed", type=int, default=420042)
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument(
        "--tilted-starts", action="store_true",
        help="Generate a new manifest using the full transfer reset orientation range",
    )
    args = parser.parse_args()
    if args.trials <= 0:
        parser.error("--trials must be positive")
    if (args.checkpoint is None) != (args.report is None):
        parser.error("Provide both --checkpoint and --report to evaluate")
    if not args.manifest.exists():
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("x") as output:
            json.dump(generate(args.seed, args.trials, args.tilted_starts), output, indent=2)
            output.write("\n")
    if args.tilted_starts and not all(
        case.get("tilted_start") for case in json.loads(args.manifest.read_text())["cases"]
    ):
        parser.error("Use a new manifest path for --tilted-starts")
    if not args.checkpoint:
        print(f"Manifest: {args.manifest}")
        return
    torch.set_num_threads(1)
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema") != 1 or not manifest.get("cases"):
        parser.error("Expected a nonempty schema-1 domain manifest")
    actor = load_actor(args.checkpoint)
    rows = [
        {
            "domain": case,
            **evaluate(
                actor,
                case["stance_seed"],
                case["friction"],
                case["push_speed_m_s"],
                domain=case,
            ),
        }
        for case in manifest["cases"]
    ]
    # Primary hold statistics use the trials without an imposed disturbance.
    unpushed = [r for r in rows if r["push_speed_m_s"] == 0]
    holds = [r["longest_hold_s"] for r in unpushed]
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "undisturbed_trials": len(holds),
        "median_undisturbed_hold_s": median(holds) if holds else None,
        "five_second_undisturbed_holds": sum(t + 1e-5 >= 5 for t in holds),
        "trials_assigned_push": len(rows) - len(unpushed),
        "trials_reaching_push_gate": sum(r["push_applied"] for r in rows),
        "post_push_half_second_recoveries": sum(
            r["recovered_half_second"] for r in rows
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps({"summary": summary, "trials": rows}, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
