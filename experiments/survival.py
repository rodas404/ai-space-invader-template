"""Confirm held-out survival using the frozen weights from both training horizons."""

import argparse
from collections import defaultdict
from collections.abc import Sequence
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from experiments.common import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    FPS,
    FRAMES_PER_MINUTE,
    METHODS,
    Policy,
    SURVIVAL_STEPS,
    bootstrap_indices,
    infer_max_steps,
    load_policies,
    paired_bootstrap_ci,
    read_episode_csv,
    refuse_existing,
    run_phase,
    write_csv,
)

GAME_SEEDS = tuple(range(2300, 2330))


def _validate_unique_rows(rows: Sequence[dict[str, Any]]) -> None:
    """Reject duplicate (policy, search_seed, game_seed) survival rows."""
    seen: set[tuple[str, int | None, int]] = set()
    for row in rows:
        key = (row["policy"], row["search_seed"], row["game_seed"])
        if key in seen:
            raise ValueError(f"Duplicate survival row for key {key}")
        seen.add(key)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate restricted mean survival and bootstrap six paired game-seed contrasts."""
    if not rows:
        raise ValueError("Cannot summarize empty survival rows")
    _validate_unique_rows(rows)
    game_seeds = sorted({row["game_seed"] for row in rows})
    search_seeds = sorted({row["search_seed"] for row in rows if row["search_seed"] is not None})
    max_steps = infer_max_steps(rows, SURVIVAL_STEPS)

    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["policy"], row["game_seed"]].append(row)

    summaries: dict[str, dict[str, Any]] = {}
    survival_by_seed: dict[str, np.ndarray] = {}
    for name in dict.fromkeys(row["policy"] for row in rows):
        games = [row for seed in game_seeds for row in groups[name, seed]]
        minutes = np.array(
            [mean(row["steps"] for row in groups[name, seed]) / FRAMES_PER_MINUTE for seed in game_seeds]
        )
        survival_by_seed[name] = minutes
        first_losses = [
            row["first_life_lost_step"] if row["first_life_lost_step"] is not None else max_steps
            for row in games
        ]
        summaries[name] = {
            "games": len(games),
            "restricted_mean_survival_minutes": float(minutes.mean()),
            "reached_limit": sum(row["stop_reason"] == "max_steps" for row in games),
            "restricted_mean_first_loss_minutes": mean(first_losses) / FRAMES_PER_MINUTE,
            "no_life_lost_at_limit": sum(row["first_life_lost_step"] is None for row in games),
        }

    raw_comparisons = [(f"{method}_long", reference) for method in METHODS for reference in (method, "manual")]
    comparisons = [(name, ref) for name, ref in raw_comparisons if name in survival_by_seed and ref in survival_by_seed]
    indices = bootstrap_indices(len(game_seeds))
    paired = []
    for name, reference in comparisons:
        delta = survival_by_seed[name] - survival_by_seed[reference]
        ci95, ci95_bonf = paired_bootstrap_ci(delta, indices, bonferroni_comparisons=len(comparisons))
        paired.append({
            "policy": name,
            "reference": reference,
            "mean_difference_minutes": float(delta.mean()),
            "ci95": ci95,
            "ci95_bonferroni": ci95_bonf,
        })

    return {
        "game_seeds": game_seeds,
        "search_seeds": search_seeds,
        "max_steps": max_steps,
        "fps": FPS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "policies": summaries,
        "paired_survival_differences": paired,
    }


def summarize_by_search_seed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize paired training-horizon survival differences per method and search seed."""
    if not rows:
        raise ValueError("Cannot summarize empty survival rows")
    _validate_unique_rows(rows)
    game_seeds = sorted({row["game_seed"] for row in rows})
    search_seeds = sorted({row["search_seed"] for row in rows if row["search_seed"] is not None})
    if not search_seeds:
        return []

    available = {(row["policy"], row["search_seed"]) for row in rows}
    pairs = [
        (method, search_seed)
        for method in METHODS
        for search_seed in search_seeds
        if (method, search_seed) in available and (f"{method}_long", search_seed) in available
    ]
    if not pairs:
        return []

    steps = {(row["policy"], row["search_seed"], row["game_seed"]): row["steps"] for row in rows}
    indices = bootstrap_indices(len(game_seeds))
    comparisons = len(pairs)
    analysis_rows: list[dict[str, Any]] = []
    for method, search_seed in pairs:
        missing = [
            (policy, search_seed, game_seed)
            for game_seed in game_seeds
            for policy in (method, f"{method}_long")
            if (policy, search_seed, game_seed) not in steps
        ]
        if missing:
            raise ValueError(f"Missing paired survival rows for {(method, search_seed)}: {missing[:3]}")
        short_steps = np.array([steps[method, search_seed, game_seed] for game_seed in game_seeds])
        long_steps = np.array([steps[f"{method}_long", search_seed, game_seed] for game_seed in game_seeds])
        delta = (long_steps - short_steps) / FRAMES_PER_MINUTE
        ci95, ci95_bonf = paired_bootstrap_ci(delta, indices, bonferroni_comparisons=comparisons)
        analysis_rows.append({
            "method": method,
            "search_seed": search_seed,
            "game_seed_start": game_seeds[0],
            "game_seed_end": game_seeds[-1],
            "paired_games": len(game_seeds),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bonferroni_comparisons": comparisons,
            "mean_minutes_training_2": float(short_steps.mean() / FRAMES_PER_MINUTE),
            "mean_minutes_training_10": float(long_steps.mean() / FRAMES_PER_MINUTE),
            "mean_difference_minutes": float(delta.mean()),
            "ci95_low": ci95[0],
            "ci95_high": ci95[1],
            "ci95_bonferroni_low": ci95_bonf[0],
            "ci95_bonferroni_high": ci95_bonf[1],
            "wins": int(np.count_nonzero(delta > 0)),
            "ties": int(np.count_nonzero(delta == 0)),
            "losses": int(np.count_nonzero(delta < 0)),
        })
    return analysis_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the planned one-hour survival evaluation.")
    parser.add_argument("--training-dir", type=Path, default=Path("results/training"))
    parser.add_argument("--long-training-dir", type=Path, default=Path("results/training_long"))
    parser.add_argument("--game-seed-start", type=int, default=GAME_SEEDS[0])
    parser.add_argument("--game-seed-count", type=int, default=len(GAME_SEEDS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("results/survival_holdout"))
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing survival outputs.")
    parser.add_argument(
        "--from-csv",
        type=Path,
        help="Recompute summary.json and search_seed_analysis.csv from an existing survival.csv.",
    )
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.game_seed_start < 0:
        parser.error("--game-seed-start must be nonnegative")
    if args.game_seed_count < 1:
        parser.error("--game-seed-count must be at least 1")
    if args.from_csv is not None and not args.from_csv.is_file():
        parser.error(f"--from-csv file does not exist: {args.from_csv}")
    if args.output_dir.exists() and not args.output_dir.is_dir():
        parser.error(f"--output-dir exists and is not a directory: {args.output_dir}")

    survival_path = args.output_dir / "survival.csv"
    summary_path = args.output_dir / "summary.json"
    analysis_path = args.output_dir / "search_seed_analysis.csv"
    output_paths = (
        [summary_path, analysis_path]
        if args.from_csv is not None
        else [survival_path, summary_path, analysis_path]
    )
    if not args.overwrite:
        refuse_existing(parser, output_paths)

    if args.from_csv is not None:
        rows = read_episode_csv(args.from_csv)
    else:
        game_seeds = tuple(range(args.game_seed_start, args.game_seed_start + args.game_seed_count))
        policies = [
            Policy("manual"),
            *load_policies(args.training_dir, args.long_training_dir, include_baselines=False),
        ]
        rows = run_phase("survival", policies, game_seeds, SURVIVAL_STEPS, args.workers)

    summary = summarize(rows)
    analysis = summarize_by_search_seed(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.from_csv is None:
        write_csv(survival_path, rows)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if analysis:
        write_csv(analysis_path, analysis)


if __name__ == "__main__":
    main()
