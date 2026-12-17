"""Optimize Space Invaders action weights without gradients."""

import argparse
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from agents.weighted_agent import WeightedAgent, Weights
from experiments.common import METHODS, init_worker, refuse_existing, write_csv
from experiments.episode import EpisodeResult, run_episode_sync

TRAIN_SEEDS = (*range(20), 42)
VALIDATION_SEEDS = range(1000, 1010)
WEIGHT_RANGES = {
    "danger": (2.0, 24.0),
    "shoot_opportunity": (0.5, 6.0),
    "movement_cost": (0.05, 0.85),
}
DE_POPULATION_SIZE = 8
DE_MUTATION_SCALE = 0.6
DE_CROSSOVER_RATE = 0.8


@dataclass
class Trial:
    candidate: int
    weights: Weights
    train_score: float
    train_steps: int
    validation_score: float | None = None
    validation_steps: int | None = None


def _run_seed_episode(task: tuple[Weights, int, int]) -> EpisodeResult:
    weights, seed, max_steps = task
    return run_episode_sync(WeightedAgent(weights), seed, max_steps)


def measure(
    weights: Weights,
    seeds: Sequence[int],
    max_steps: int,
    executor: ProcessPoolExecutor | None = None,
) -> tuple[float, int]:
    """Evaluate weights across ``seeds`` and return the mean score and total steps."""
    tasks = [(weights, seed, max_steps) for seed in seeds]
    results = list(executor.map(_run_seed_episode, tasks) if executor is not None else map(_run_seed_episode, tasks))
    return mean(result.score for result in results), sum(result.steps for result in results)


def propose_weights(rng: np.random.Generator, center: Weights | None = None) -> Weights:
    """Sample the full search space or a bounded neighborhood around the best weights."""
    values: dict[str, float] = {}
    for name, (lower, upper) in WEIGHT_RANGES.items():
        if center is not None:
            current = getattr(center, name)
            radius = 0.1 * (upper - lower)
            lower = max(lower, current - radius)
            upper = min(upper, current + radius)
        values[name] = float(rng.uniform(lower, upper))
    return Weights(**values)


def differential_candidate(rng: np.random.Generator, population: list[Trial], target: int) -> Weights:
    """Mutate the best vector using two distinct donors and cross it with the target."""
    best = max(range(len(population)), key=lambda index: population[index].train_score)
    donors = [index for index in range(len(population)) if index not in (best, target)]
    first, second = rng.choice(donors, size=2, replace=False)
    cross = rng.random(len(WEIGHT_RANGES)) < DE_CROSSOVER_RATE
    cross[rng.integers(len(WEIGHT_RANGES))] = True

    values: dict[str, float] = {}
    for index, (name, (lower, upper)) in enumerate(WEIGHT_RANGES.items()):
        value = getattr(population[target].weights, name)
        if cross[index]:
            difference = getattr(population[first].weights, name) - getattr(population[second].weights, name)
            mutant = getattr(population[best].weights, name) + DE_MUTATION_SCALE * difference
            value = min(upper, max(lower, mutant))
        values[name] = value
    return Weights(**values)


def train(
    samples: int,
    search_seed: int,
    max_steps: int,
    *,
    method: str = "random",
    workers: int = 1,
    progress: Callable[[str], None] | None = None,
) -> tuple[Trial, list[Trial]]:
    """Use training scores to guide the search and validation scores to select the winner."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method!r}")
    if samples < 1:
        raise ValueError("samples must be at least 1")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if search_seed < 0:
        raise ValueError("search_seed must be nonnegative")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if method == "de" and samples <= DE_POPULATION_SIZE:
        raise ValueError(f"method 'de' needs at least {DE_POPULATION_SIZE + 1} samples")

    rng = np.random.default_rng(search_seed)
    manual_weights = Weights()
    executor_cm: AbstractContextManager[ProcessPoolExecutor | None] = (
        ProcessPoolExecutor(max_workers=workers, initializer=init_worker)
        if workers > 1
        else nullcontext()
    )

    with executor_cm as executor:
        score, steps = measure(manual_weights, TRAIN_SEEDS, max_steps, executor)
        best = Trial(0, manual_weights, score, steps)
        trials = [best]
        if progress is not None:
            progress(f"Candidate 0/{samples} | training mean {best.train_score:.1f}")

        population: list[Trial] = []
        generation: list[Trial] = []
        for index in range(1, samples + 1):
            if method == "de" and len(population) == DE_POPULATION_SIZE:
                target = len(generation)
                weights = differential_candidate(rng, population, target)
            else:
                center = best.weights if method == "local" else None
                weights = propose_weights(rng, center)

            score, steps = measure(weights, TRAIN_SEEDS, max_steps, executor)
            trial = Trial(index, weights, score, steps)
            trials.append(trial)
            if trial.train_score > best.train_score:
                best = trial
            if progress is not None:
                progress(f"Candidate {index}/{samples} | training mean {score:.1f}")

            if method == "de":
                if len(population) < DE_POPULATION_SIZE:
                    population.append(trial)
                else:
                    parent = population[len(generation)]
                    generation.append(trial if trial.train_score > parent.train_score else parent)
                    if len(generation) == DE_POPULATION_SIZE:
                        population, generation = generation, []

        finalists = [trials[0], *sorted(trials[1:], key=lambda trial: trial.train_score, reverse=True)[:5]]
        winner = finalists[0]
        best_validation = float("-inf")
        for trial in finalists:
            score, steps = measure(trial.weights, VALIDATION_SEEDS, max_steps, executor)
            trial.validation_score = score
            trial.validation_steps = steps
            if score > best_validation:
                winner, best_validation = trial, score
            if progress is not None:
                progress(f"Candidate {trial.candidate} | validation mean {score:.1f}")

    return winner, trials


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the weighted agent with derivative-free search.")
    parser.add_argument("--method", choices=METHODS, default="random")
    parser.add_argument("--samples", type=int, default=32, help="Number of proposed weight combinations.")
    parser.add_argument("--search-seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=3600)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, help="Destination for the CSV and weights JSON.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing training.csv or weights.json in --output-dir.",
    )
    args = parser.parse_args()
    if args.samples < 1 or args.max_steps < 1 or args.search_seed < 0:
        parser.error("--samples and --max-steps must be positive, and --search-seed must be nonnegative")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.method == "de" and args.samples <= DE_POPULATION_SIZE:
        parser.error(f"--method de needs at least {DE_POPULATION_SIZE + 1} samples")

    output_dir = args.output_dir or Path("results/training") / args.method / str(args.search_seed)
    if output_dir.exists() and not output_dir.is_dir():
        parser.error(f"--output-dir exists and is not a directory: {output_dir}")
    if not args.overwrite:
        refuse_existing(parser, (output_dir / "weights.json", output_dir / "training.csv"))

    winner, trials = train(
        args.samples,
        args.search_seed,
        args.max_steps,
        method=args.method,
        workers=args.workers,
        progress=lambda msg: print(msg, flush=True),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "candidate": trial.candidate,
            **asdict(trial.weights),
            "train_score": trial.train_score,
            "validation_score": trial.validation_score,
            "train_steps": trial.train_steps,
            "validation_steps": trial.validation_steps,
            "selected": trial is winner,
            "method": args.method,
            "search_seed": args.search_seed,
            "max_steps": args.max_steps,
        }
        for trial in trials
    ]
    write_csv(output_dir / "training.csv", rows)

    (output_dir / "weights.json").write_text(
        json.dumps(asdict(winner.weights), indent=2) + "\n", encoding="utf-8"
    )
    print(f"Selected candidate {winner.candidate}. Saved results to {output_dir}.")


if __name__ == "__main__":
    main()
