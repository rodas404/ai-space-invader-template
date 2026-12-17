"""Evaluate both blocks of the random-search replication."""

import argparse
from collections.abc import Sequence
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from agents.weighted_agent import load_weights
from experiments.common import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    FRAMES_PER_MINUTE,
    SEARCH_SEEDS,
    Policy,
    SURVIVAL_STEPS,
    TEST_STEPS,
    infer_max_steps,
    read_episode_csv,
    refuse_existing,
    run_phase,
    two_way_bootstrap_ci,
    write_csv,
)

ORIGINAL_SEEDS = SEARCH_SEEDS
REPLICATION_SEEDS = (37, 47, 57, 67, 77, 87, 97)
FIRST_BLOCK_SEEDS = ORIGINAL_SEEDS + REPLICATION_SEEDS
NEW_SEEDS = (107, 117, 127, 137, 147, 157, 167, 177, 187, 197, 207, 217, 227)
GAME_SEEDS = tuple(range(2400, 2430))
ROOT = Path("results/random_replication")
EXTENDED_ROOT = Path("results/random_replication_extended")


def load_policies(
    extended: bool = False,
    *,
    root: Path = ROOT,
    extended_root: Path = EXTENDED_ROOT,
    original_short_dir: Path = Path("results/training/random"),
    original_long_dir: Path = Path("results/training_long/random"),
) -> list[Policy]:
    """Load the baseline and random-search policies for the standard or extended block."""
    policies = [] if extended else [Policy("manual")]
    seeds = NEW_SEEDS if extended else FIRST_BLOCK_SEEDS
    active_root = extended_root if extended else root
    for horizon, original in (("short", original_short_dir), ("long", original_long_dir)):
        for seed in seeds:
            directory = original if seed in ORIGINAL_SEEDS else active_root / f"training_{horizon}"
            weights = load_weights(directory / str(seed) / "weights.json")
            policies.append(Policy(horizon, seed, weights))
    return policies


def _validate_unique_rows(rows: Sequence[dict[str, Any]], label: str) -> None:
    """Reject duplicate (policy, search_seed, game_seed) rows or mixed max_steps."""
    seen: set[tuple[str, int | None, int]] = set()
    for row in rows:
        key = (row["policy"], row["search_seed"], row["game_seed"])
        if key in seen:
            raise ValueError(f"Duplicate {label} row for key {key}")
        seen.add(key)
    infer_max_steps(rows, 0)


def paired_differences(
    rows: Sequence[dict[str, Any]],
    metric: str,
    search_seeds: Sequence[int] = FIRST_BLOCK_SEEDS,
    game_seeds: Sequence[int] = GAME_SEEDS,
) -> np.ndarray:
    """Align the two horizons by search seed and game seed."""
    values: dict[tuple[str, int | None, int], Any] = {}
    for row in rows:
        key = (row["policy"], row["search_seed"], row["game_seed"])
        if key in values:
            raise ValueError(f"Duplicate row for key {key}")
        values[key] = row[metric]
    missing = [
        (horizon, search_seed, game_seed)
        for search_seed in search_seeds
        for game_seed in game_seeds
        for horizon in ("long", "short")
        if (horizon, search_seed, game_seed) not in values
    ]
    if missing:
        raise ValueError(f"Missing paired rows for metric {metric!r}: {missing[:3]}")
    return np.array([
        [values["long", search_seed, game_seed] - values["short", search_seed, game_seed] for game_seed in game_seeds]
        for search_seed in search_seeds
    ])


def summarize_policy_metrics(
    test_rows: Sequence[dict[str, Any]],
    survival_rows: Sequence[dict[str, Any]],
    *,
    policy: str,
    search_seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute game counts, mean survival duration, limit reach count, and two-minute score."""
    allowed_seeds = set(search_seeds) if search_seeds is not None else None
    games = [
        row
        for row in survival_rows
        if row["policy"] == policy and (allowed_seeds is None or row["search_seed"] in allowed_seeds)
    ]
    score_rows = [
        row
        for row in test_rows
        if row["policy"] == policy and (allowed_seeds is None or row["search_seed"] in allowed_seeds)
    ]
    if not games or not score_rows:
        raise ValueError(f"Missing evaluation rows for policy {policy!r}")
    game_keys = {(row["search_seed"], row["game_seed"]) for row in games}
    score_keys = {(row["search_seed"], row["game_seed"]) for row in score_rows}
    if len(games) != len(game_keys) or len(score_rows) != len(score_keys) or game_keys != score_keys:
        raise ValueError(f"Mismatched or duplicate keys between test and survival for policy {policy!r}")
    scores = [row["score"] for row in score_rows]
    return {
        "games": len(games),
        "mean_survival_minutes": mean(row["steps"] for row in games) / FRAMES_PER_MINUTE,
        "reached_limit": sum(row["stop_reason"] == "max_steps" for row in games),
        "mean_score_at_two_minutes": mean(scores),
    }


def training_frames(root: Path, seeds: Sequence[int]) -> dict[str, int]:
    """Count training and validation frames recorded across a set of search seeds."""
    frames: dict[str, int] = {}
    for horizon in ("short", "long"):
        total = 0
        for seed in seeds:
            path = root / f"training_{horizon}" / str(seed) / "training.csv"
            with path.open(newline="", encoding="utf-8") as file:
                total += sum(
                    int(row["train_steps"]) + int(row["validation_steps"] or 0)
                    for row in csv.DictReader(file)
                )
        frames[horizon] = total
    return frames


def summarize(
    test: list[dict[str, Any]],
    survival: list[dict[str, Any]],
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Estimate the replication contrast with uncertainty over both paired seed dimensions."""
    if not test or not survival:
        raise ValueError("Cannot summarize empty test or survival rows")
    _validate_unique_rows(test, "test")
    _validate_unique_rows(survival, "survival")
    game_seeds = sorted({row["game_seed"] for row in survival})
    test_seeds = sorted({row["game_seed"] for row in test})
    if test_seeds != game_seeds:
        raise ValueError("Mismatched game_seeds between test and survival")
    survival_deltas = paired_differences(survival, "steps", FIRST_BLOCK_SEEDS, game_seeds) / FRAMES_PER_MINUTE
    score_deltas = paired_differences(test, "score", FIRST_BLOCK_SEEDS, game_seeds)
    replicate = np.isin(FIRST_BLOCK_SEEDS, REPLICATION_SEEDS)
    observed = survival_deltas[replicate]

    groups = {
        group: {
            name: summarize_policy_metrics(
                test,
                survival,
                policy=name,
                search_seeds=None if name == "manual" else seeds,
            )
            for name in ("manual", "short", "long")
        }
        for group, seeds in (("replication", REPLICATION_SEEDS), ("all_runs", FIRST_BLOCK_SEEDS))
    }

    return {
        "game_seeds": game_seeds,
        "replication_search_seeds": list(REPLICATION_SEEDS),
        "original_search_seeds": list(ORIGINAL_SEEDS),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "primary_replication_survival": {
            "mean_difference_minutes": float(observed.mean()),
            "ci95": two_way_bootstrap_ci(observed),
        },
        "all_runs_mean_survival_difference_minutes": float(survival_deltas.mean()),
        "replication_mean_score_difference_at_two_minutes": float(score_deltas[replicate].mean()),
        "mean_differences_by_search_seed": {
            str(seed): {
                "survival_minutes": float(survival_deltas[index].mean()),
                "score_at_two_minutes": float(score_deltas[index].mean()),
            }
            for index, seed in enumerate(FIRST_BLOCK_SEEDS)
        },
        "training_and_validation_frames_new_runs": training_frames(root, REPLICATION_SEEDS),
        **groups,
    }


def prior_rows(
    prior_eval_dir: Path,
    phase: str,
    *,
    game_seeds: Sequence[int] = GAME_SEEDS,
    expected_max_steps: int | None = None,
) -> list[dict[str, Any]]:
    """Load manual baseline and replication-seed rows from a prior evaluation CSV."""
    rows = read_episode_csv(prior_eval_dir / f"{phase}.csv")
    filtered = [row for row in rows if row["policy"] == "manual" or row["search_seed"] in REPLICATION_SEEDS]

    if expected_max_steps is not None:
        mismatched = sorted({row["max_steps"] for row in filtered if row["max_steps"] != expected_max_steps})
        if mismatched:
            raise ValueError(f"Expected max_steps={expected_max_steps} in {phase}.csv, found {mismatched}")

    expected = {("manual", None, game_seed) for game_seed in game_seeds} | {
        (horizon, search_seed, game_seed)
        for horizon in ("short", "long")
        for search_seed in REPLICATION_SEEDS
        for game_seed in game_seeds
    }
    actual = [(row["policy"], row["search_seed"], row["game_seed"]) for row in filtered]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError(f"Prior {phase} rows in {prior_eval_dir} do not match expected coverage")
    return filtered


def summarize_group(
    test: list[dict[str, Any]],
    survival: list[dict[str, Any]],
    seeds: tuple[int, ...],
    *,
    game_seeds: Sequence[int] = GAME_SEEDS,
) -> dict[str, Any]:
    """Estimate the survival contrast by resampling paired search and game seeds."""
    delta = paired_differences(survival, "steps", seeds, game_seeds) / FRAMES_PER_MINUTE
    score_delta = paired_differences(test, "score", seeds, game_seeds)
    per_seed = delta.mean(axis=1)
    return {
        "search_seeds": list(seeds),
        "mean_difference_minutes": float(delta.mean()),
        "ci95": two_way_bootstrap_ci(delta),
        "search_seed_wins": int(np.count_nonzero(per_seed > 0)),
        "search_seed_ties": int(np.count_nonzero(per_seed == 0)),
        "search_seed_losses": int(np.count_nonzero(per_seed < 0)),
        "difference_minutes_by_search_seed": {str(seed): float(value) for seed, value in zip(seeds, per_seed)},
        "mean_score_difference_at_two_minutes": float(score_delta.mean()),
        "policies": {
            horizon: summarize_policy_metrics(test, survival, policy=horizon, search_seeds=seeds)
            for horizon in ("short", "long")
        },
    }


def summarize_extended(
    test: list[dict[str, Any]],
    survival: list[dict[str, Any]],
    *,
    extended_root: Path = EXTENDED_ROOT,
) -> dict[str, Any]:
    """Report the new block, the combined estimate, the manual reference and training cost."""
    if not test or not survival:
        raise ValueError("Cannot summarize empty test or survival rows")
    _validate_unique_rows(test, "test")
    _validate_unique_rows(survival, "survival")
    game_seeds = sorted({row["game_seed"] for row in survival})
    test_seeds = sorted({row["game_seed"] for row in test})
    if test_seeds != game_seeds:
        raise ValueError("Mismatched game_seeds between test and survival")
    return {
        "game_seeds": game_seeds,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "new_pairs": summarize_group(test, survival, NEW_SEEDS, game_seeds=game_seeds),
        "combined_pairs": summarize_group(test, survival, REPLICATION_SEEDS + NEW_SEEDS, game_seeds=game_seeds),
        "manual": summarize_policy_metrics(test, survival, policy="manual"),
        "training_and_validation_frames_new_runs": training_frames(extended_root, NEW_SEEDS),
    }


def _resolve_root(explicit: Path | None, default: Path, from_csv_dir: Path | None) -> Path:
    if explicit is not None:
        return explicit
    if from_csv_dir is not None and (from_csv_dir.parent / "training_short").is_dir():
        return from_csv_dir.parent
    return default


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the frozen random-search replication.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--extended", action="store_true", help="Extend the evaluation to 20 search seed pairs.")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--extended-root", type=Path)
    parser.add_argument("--training-dir", type=Path, default=Path("results/training/random"))
    parser.add_argument("--long-training-dir", type=Path, default=Path("results/training_long/random"))
    parser.add_argument("--prior-evaluation-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing replication outputs.")
    parser.add_argument(
        "--from-csv-dir",
        type=Path,
        help="Recompute summary.json from existing test.csv and survival.csv without rerunning games.",
    )
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    root = _resolve_root(args.root, ROOT, None if args.extended else args.from_csv_dir)
    extended_root = _resolve_root(args.extended_root, EXTENDED_ROOT, args.from_csv_dir if args.extended else None)
    prior_eval_dir = args.prior_evaluation_dir or (root / "evaluation")
    output_dir = args.output_dir or ((extended_root if args.extended else root) / "evaluation")
    if output_dir.exists() and not output_dir.is_dir():
        parser.error(f"--output-dir exists and is not a directory: {output_dir}")

    test_path = output_dir / "test.csv"
    survival_path = output_dir / "survival.csv"
    summary_path = output_dir / "summary.json"
    output_paths = [summary_path] if args.from_csv_dir is not None else [test_path, survival_path, summary_path]
    if not args.overwrite:
        refuse_existing(parser, output_paths)

    if args.from_csv_dir is not None:
        source_test = args.from_csv_dir / "test.csv"
        source_survival = args.from_csv_dir / "survival.csv"
        if not source_test.is_file() or not source_survival.is_file():
            parser.error(f"--from-csv-dir must contain test.csv and survival.csv: {args.from_csv_dir}")
        test = read_episode_csv(source_test)
        survival = read_episode_csv(source_survival)
    else:
        policies = load_policies(
            args.extended,
            root=root,
            extended_root=extended_root,
            original_short_dir=args.training_dir,
            original_long_dir=args.long_training_dir,
        )
        test = prior_rows(prior_eval_dir, "test", expected_max_steps=TEST_STEPS) if args.extended else []
        survival = prior_rows(prior_eval_dir, "survival", expected_max_steps=SURVIVAL_STEPS) if args.extended else []
        test.extend(run_phase("test", policies, GAME_SEEDS, TEST_STEPS, args.workers))
        survival.extend(run_phase("survival", policies, GAME_SEEDS, SURVIVAL_STEPS, args.workers))

    summary = (
        summarize_extended(test, survival, extended_root=extended_root)
        if args.extended
        else summarize(test, survival, root=root)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.from_csv_dir is None:
        write_csv(test_path, test)
        write_csv(survival_path, survival)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
