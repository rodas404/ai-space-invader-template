"""Evaluate the frozen agents on held-out Space Invaders seeds."""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np

from experiments.common import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    DUMMY_SEED,
    METRICS,
    METHODS,
    Policy,
    SEARCH_SEEDS,
    SURVIVAL_STEPS,
    TEST_STEPS,
    bootstrap_indices,
    load_policies,
    paired_bootstrap_ci,
    read_episode_csv,
    run_phase,
    run_trial,
    write_csv,
)

__all__ = [
    "BOOTSTRAP_SAMPLES",
    "BOOTSTRAP_SEED",
    "DUMMY_SEED",
    "LONG_TEST_SEED_START",
    "METRICS",
    "METHODS",
    "Policy",
    "SEARCH_SEEDS",
    "SURVIVAL_SEED_COUNT",
    "SURVIVAL_STEPS",
    "TEST_SEEDS",
    "TEST_STEPS",
    "bootstrap_indices",
    "load_policies",
    "main",
    "paired_bootstrap_ci",
    "read_episode_csv",
    "read_test_csv",
    "run_phase",
    "run_trial",
    "summarize_survival",
    "summarize_test",
    "write_csv",
]

TEST_SEEDS = tuple(range(2100, 2130))
LONG_TEST_SEED_START = 2200
SURVIVAL_SEED_COUNT = 3
read_test_csv = read_episode_csv


def _infer_max_steps(rows: Sequence[dict[str, Any]], default: int) -> int:
    values = {int(row["max_steps"]) for row in rows if "max_steps" in row and row["max_steps"] is not None}
    if not values:
        return default
    if len(values) > 1:
        raise ValueError(f"Mixed max_steps values in rows: {sorted(values)}")
    return next(iter(values))


def summarize_test(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Average search runs within each game seed and resample the paired score differences."""
    if not rows:
        raise ValueError("Cannot summarize empty test rows")
    policies = tuple(dict.fromkeys(row["policy"] for row in rows))
    seeds = sorted({row["game_seed"] for row in rows})
    max_steps = _infer_max_steps(rows, TEST_STEPS)
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {(name, seed): [] for name in policies for seed in seeds}
    for row in rows:
        groups[row["policy"], row["game_seed"]].append(row)

    summaries: dict[str, dict[str, dict[str, float]]] = {}
    scores_by_seed: dict[str, np.ndarray] = {}
    for name in policies:
        averages = {
            metric: [mean(row[metric] for row in groups[name, seed]) for seed in seeds]
            for metric in METRICS
        }
        summaries[name] = {
            metric: {
                "mean": mean(values),
                "std_across_game_seeds": stdev(values) if len(values) >= 2 else 0.0,
            }
            for metric, values in averages.items()
        }
        scores_by_seed[name] = np.asarray(averages["score"])

    if all(f"{method}_long" in policies for method in METHODS):
        raw_comparisons = [(f"{method}_long", reference) for method in METHODS for reference in ("manual", method)]
    else:
        raw_comparisons = [(method, "manual") for method in METHODS] + [("local", "random"), ("de", "random")]
    comparisons = [(name, ref) for name, ref in raw_comparisons if name in scores_by_seed and ref in scores_by_seed]

    indices = bootstrap_indices(len(seeds))
    paired = []
    for name, reference in comparisons:
        delta = scores_by_seed[name] - scores_by_seed[reference]
        ci95, ci95_bonf = paired_bootstrap_ci(delta, indices, bonferroni_comparisons=len(comparisons))
        paired.append({
            "policy": name,
            "reference": reference,
            "mean_difference": float(delta.mean()),
            "ci95": ci95,
            "ci95_bonferroni": ci95_bonf,
            "higher_seeds": int(np.count_nonzero(delta > 0)),
            "tied_seeds": int(np.count_nonzero(delta == 0)),
            "lower_seeds": int(np.count_nonzero(delta < 0)),
        })

    run_scores: dict[str, dict[str, list[int]]] = {}
    for method in policies:
        search_seeds = sorted(
            {row["search_seed"] for row in rows if row["policy"] == method and row["search_seed"] is not None}
        )
        if not search_seeds:
            continue
        run_scores[method] = {
            str(seed): [row["score"] for row in rows if row["policy"] == method and row["search_seed"] == seed]
            for seed in search_seeds
        }
    run_means = {method: {seed: mean(scores) for seed, scores in runs.items()} for method, runs in run_scores.items()}
    run_std = {
        method: {seed: stdev(scores) if len(scores) >= 2 else 0.0 for seed, scores in runs.items()}
        for method, runs in run_scores.items()
    }
    return {
        "game_seeds": seeds,
        "max_steps": max_steps,
        "policies": summaries,
        "mean_score_by_search_run": run_means,
        "std_score_by_search_run": run_std,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "paired_score_differences": paired,
    }


def summarize_survival(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count first-life losses and distinguish censored games from Game Over."""
    policies = {}
    for name in dict.fromkeys(row["policy"] for row in rows):
        games = [row for row in rows if row["policy"] == name]
        first_losses = [row["first_life_lost_step"] for row in games if row["first_life_lost_step"] is not None]
        policies[name] = {
            "games": len(games),
            "first_life_losses": len(first_losses),
            "censored_first_life_losses": len(games) - len(first_losses),
            "earliest_first_life_loss": min(first_losses, default=None),
            "latest_first_life_loss": max(first_losses, default=None),
            "game_overs": sum(row["stop_reason"] == "game_over" for row in games),
        }
    seeds = sorted({row["game_seed"] for row in rows})
    max_steps = _infer_max_steps(rows, SURVIVAL_STEPS)
    return {"game_seeds": seeds, "max_steps": max_steps, "policies": policies}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agents on the reserved game seeds.")
    parser.add_argument("--training-dir", type=Path, default=Path("results/training"))
    parser.add_argument("--long-training-dir", type=Path, help="Include weights from the long training runs.")
    parser.add_argument("--test-seed-start", type=int, help="First of the 30 consecutive test seeds.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--survival-only", action="store_true", help="Reuse test.csv and replay only the long games.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing evaluation outputs.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    seed_start = args.test_seed_start
    if seed_start is None:
        seed_start = LONG_TEST_SEED_START if args.long_training_dir else TEST_SEEDS[0]
    if seed_start < 0:
        parser.error("--test-seed-start must be nonnegative")
    test_seeds = tuple(range(seed_start, seed_start + len(TEST_SEEDS)))
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = Path("results/evaluation_long" if args.long_training_dir else "results/evaluation")

    test_path = output_dir / "test.csv"
    survival_path = output_dir / "survival.csv"
    summary_path = output_dir / "summary.json"
    if not args.overwrite and not args.survival_only:
        existing = [path for path in (test_path, survival_path, summary_path) if path.exists()]
        if existing:
            joined = ", ".join(str(path) for path in existing)
            parser.error(f"output file(s) already exist (pass --overwrite to replace): {joined}")

    policies = load_policies(args.training_dir, args.long_training_dir)
    if args.survival_only:
        if not test_path.is_file():
            parser.error("--survival-only requires an existing test.csv in --output-dir")
        test = read_episode_csv(test_path)
        expected = {(policy.name, policy.search_seed, seed) for policy in policies for seed in test_seeds}
        actual = {(row["policy"], row["search_seed"], row["game_seed"]) for row in test}
        if actual != expected or len(test) != len(expected):
            parser.error("test.csv does not match the requested agents and seeds")
    else:
        test = run_phase("test", policies, test_seeds, TEST_STEPS, args.workers)
    survival = run_phase("survival", policies, test_seeds[:SURVIVAL_SEED_COUNT], SURVIVAL_STEPS, args.workers)
    summary = summarize_test(test)
    summary["survival"] = summarize_survival(survival)

    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.survival_only:
        write_csv(test_path, test)
    write_csv(survival_path, survival)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
