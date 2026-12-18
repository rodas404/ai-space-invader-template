"""Swap weights between the 2-minute and 10-minute Random Search policies and measure survival."""

import argparse
import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from agents.weighted_agent import Weights, load_weights
from experiments.common import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    FPS,
    FRAMES_PER_MINUTE,
    SEARCH_SEEDS,
    SURVIVAL_STEPS,
    Policy,
    bootstrap_indices,
    infer_max_steps,
    paired_bootstrap_ci,
    read_episode_csv,
    refuse_existing,
    run_phase,
    write_csv,
)

GAME_SEEDS = tuple(range(2500, 2530))
SWAPPED_WEIGHTS = ("danger", "shoot_opportunity", "movement_cost")
INTERACTION = "danger_x_movement_cost"
EFFECTS = (*SWAPPED_WEIGHTS, INTERACTION)
# One letter per swapped weight: S takes the value of 2-minute training, L of 10-minute training.
CONFIGS = tuple("".join(letters) for letters in itertools.product("SL", repeat=len(SWAPPED_WEIGHTS)))


def swap_weights(short: Weights, long: Weights, config: str) -> Weights:
    """Combine two weight vectors, taking each swapped weight from the source named in ``config``."""
    if config not in CONFIGS:
        raise ValueError(f"Unknown configuration: {config!r}")
    sources = {"S": short, "L": long}
    values = {name: getattr(sources[letter], name) for name, letter in zip(SWAPPED_WEIGHTS, config)}
    return Weights(**values)


def swap_policies(training_dir: Path, long_training_dir: Path) -> list[Policy]:
    """Build the eight weight combinations of each original Random Search pair."""
    policies = []
    for seed in SEARCH_SEEDS:
        short = load_weights(training_dir / "random" / str(seed) / "weights.json")
        long = load_weights(long_training_dir / "random" / str(seed) / "weights.json")
        policies.extend(Policy(f"swap_{config}", seed, swap_weights(short, long, config)) for config in CONFIGS)
    return policies


def effect_deltas(minutes: np.ndarray) -> dict[str, np.ndarray]:
    """Return per-game effects from a ``(2, 2, 2, games)`` array indexed by danger, shoot and movement."""
    deltas = {
        name: np.diff(minutes, axis=axis).squeeze(axis).mean(axis=(0, 1))
        for axis, name in enumerate(SWAPPED_WEIGHTS)
    }
    movement = minutes[:, :, 1] - minutes[:, :, 0]
    deltas[INTERACTION] = (movement[1] - movement[0]).mean(axis=0)
    return deltas


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize survival per configuration and bootstrap the paired effects over game seeds."""
    if not rows:
        raise ValueError("Cannot summarize empty survival rows")
    game_seeds = sorted({row["game_seed"] for row in rows})
    search_seeds = sorted({row["search_seed"] for row in rows})
    by_key = {(row["search_seed"], row["policy"], row["game_seed"]): row for row in rows}
    if len(by_key) != len(rows) or len(rows) != len(search_seeds) * len(CONFIGS) * len(game_seeds):
        raise ValueError("Expected exactly one row per search seed, configuration and game seed")

    indices = bootstrap_indices(len(game_seeds))
    comparisons = len(search_seeds) * len(EFFECTS)
    configurations = []
    effects = []
    for search_seed in search_seeds:
        table = []
        for config in CONFIGS:
            games = [by_key[search_seed, f"swap_{config}", game_seed] for game_seed in game_seeds]
            minutes = np.array([row["steps"] for row in games]) / FRAMES_PER_MINUTE
            table.append(minutes)
            configurations.append({
                "search_seed": search_seed,
                "config": config,
                "restricted_mean_survival_minutes": float(minutes.mean()),
                "std_across_game_seeds": float(minutes.std(ddof=1)) if len(minutes) > 1 else None,
                "reached_limit": sum(row["stop_reason"] == "max_steps" for row in games),
                "games": len(games),
            })
        for name, delta in effect_deltas(np.array(table).reshape(2, 2, 2, len(game_seeds))).items():
            ci95, ci95_bonf = paired_bootstrap_ci(delta, indices, bonferroni_comparisons=comparisons)
            effects.append({
                "search_seed": search_seed,
                "effect": name,
                "mean_difference_minutes": float(delta.mean()),
                "ci95": ci95,
                "ci95_bonferroni": ci95_bonf,
            })
    return {
        "game_seeds": game_seeds,
        "search_seeds": search_seeds,
        "max_steps": infer_max_steps(rows, SURVIVAL_STEPS),
        "fps": FPS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "bonferroni_comparisons": comparisons,
        "config_letters": list(SWAPPED_WEIGHTS),
        "configurations": configurations,
        "effects": effects,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure survival after swapping weights between training lengths.")
    parser.add_argument("--training-dir", type=Path, default=Path("results/training"))
    parser.add_argument("--long-training-dir", type=Path, default=Path("results/training_long"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("results/weight_swap"))
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    parser.add_argument("--from-csv", type=Path, help="Recompute summary.json from an existing survival.csv.")
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.from_csv is not None and not args.from_csv.is_file():
        parser.error(f"--from-csv file does not exist: {args.from_csv}")
    if args.output_dir.exists() and not args.output_dir.is_dir():
        parser.error(f"--output-dir exists and is not a directory: {args.output_dir}")

    survival_path = args.output_dir / "survival.csv"
    summary_path = args.output_dir / "summary.json"
    if not args.overwrite:
        refuse_existing(parser, [summary_path] if args.from_csv is not None else [survival_path, summary_path])

    if args.from_csv is not None:
        rows = read_episode_csv(args.from_csv)
    else:
        policies = swap_policies(args.training_dir, args.long_training_dir)
        rows = run_phase("weight swap", policies, GAME_SEEDS, SURVIVAL_STEPS, args.workers)

    summary = summarize(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.from_csv is None:
        write_csv(survival_path, rows)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
