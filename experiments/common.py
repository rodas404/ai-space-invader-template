"""Shared constants, policy loading, CSV I/O, bootstrap helpers, and parallel runners."""

import argparse
import asyncio
import csv
import logging
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from agents.base_agent import BaseAgent
from agents.dummy_agent import DummyAgent
from agents.scripted_agent import ScriptedAgent
from agents.weighted_agent import WeightedAgent, Weights, load_weights
from experiments.episode import run_episode, run_episode_sync

FPS = 30
FRAMES_PER_MINUTE = FPS * 60
TEST_STEPS = 3600
SURVIVAL_STEPS = 108000
METHODS = ("random", "local", "de")
SEARCH_SEEDS = (7, 17, 27)
DUMMY_SEED = 7
BOOTSTRAP_SEED = 2026
BOOTSTRAP_SAMPLES = 10000
METRICS = ("score", "waves_cleared", "lives_lost")

_INT_COLUMNS = ("max_steps", "game_seed", "score", "waves_cleared", "lives_lost", "steps")
_OPTIONAL_INT_COLUMNS = ("search_seed", "agent_seed", "first_life_lost_step")


@dataclass(frozen=True)
class Policy:
    name: str
    search_seed: int | None = None
    weights: Weights | None = None


def load_policies(
    training_dir: Path,
    long_training_dir: Path | None = None,
    *,
    include_baselines: bool = True,
    methods: Sequence[str] = METHODS,
    search_seeds: Sequence[int] = SEARCH_SEEDS,
) -> list[Policy]:
    """Load baseline policies and frozen training weights from one or two horizons."""
    policies = [Policy("dummy"), Policy("scripted"), Policy("manual")] if include_baselines else []
    cohorts = [(training_dir, "")]
    if long_training_dir is not None:
        cohorts.append((long_training_dir, "_long"))
    for directory, suffix in cohorts:
        for method in methods:
            for seed in search_seeds:
                path = directory / method / str(seed) / "weights.json"
                policies.append(Policy(method + suffix, seed, load_weights(path)))
    return policies


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write non-empty row mappings to a UTF-8 CSV file."""
    if not rows:
        raise ValueError("Cannot write empty CSV")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_episode_csv(path: Path) -> list[dict[str, Any]]:
    """Read an episode CSV file and convert all numeric columns to Python ints or None."""
    with path.open(newline="", encoding="utf-8") as file:
        rows: list[dict[str, Any]] = []
        for raw in csv.DictReader(file):
            parsed: dict[str, Any] = dict(raw)
            for column in _INT_COLUMNS:
                parsed[column] = int(raw[column])
            for column in _OPTIONAL_INT_COLUMNS:
                value = raw[column]
                parsed[column] = int(value) if value != "" else None
            rows.append(parsed)
        return rows


def infer_max_steps(rows: Sequence[dict[str, Any]], default: int) -> int:
    """Return the single max_steps shared by all rows, or ``default`` when there are none."""
    values = {int(row["max_steps"]) for row in rows if row.get("max_steps") not in (None, "")}
    if not values:
        return default
    if len(values) > 1:
        raise ValueError(f"Mixed max_steps values in rows: {sorted(values)}")
    return next(iter(values))


def refuse_existing(parser: argparse.ArgumentParser, paths: Iterable[Path]) -> None:
    """Exit with a usage error if any output path already exists."""
    existing = [path for path in paths if path.exists()]
    if existing:
        joined = ", ".join(str(path) for path in existing)
        parser.error(f"output file(s) already exist (pass --overwrite to replace): {joined}")


def bootstrap_indices(
    count: int,
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Generate paired bootstrap index matrices of shape ``(samples, count)``."""
    if count < 1:
        raise ValueError("count must be at least 1")
    if samples < 1:
        raise ValueError("samples must be at least 1")
    rng = np.random.default_rng(seed)
    return rng.integers(count, size=(samples, count))


def paired_bootstrap_ci(
    deltas: np.ndarray,
    indices: np.ndarray,
    *,
    bonferroni_comparisons: int = 1,
) -> tuple[list[float], list[float]]:
    """Return unadjusted and Bonferroni-adjusted 95% paired bootstrap intervals."""
    if bonferroni_comparisons < 1:
        raise ValueError("bonferroni_comparisons must be at least 1")
    bootstrap_means = deltas[indices].mean(axis=1)
    ci95 = np.quantile(bootstrap_means, (0.025, 0.975)).tolist()
    adjusted_tail = 0.025 / bonferroni_comparisons
    ci95_bonf = np.quantile(bootstrap_means, (adjusted_tail, 1 - adjusted_tail)).tolist()
    return ci95, ci95_bonf


def two_way_bootstrap_ci(
    deltas: np.ndarray,
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> list[float]:
    """Resample search seeds and game seeds independently for a 2D contrast array."""
    if samples < 1:
        raise ValueError("samples must be at least 1")
    search_count, game_count = deltas.shape
    if search_count < 1 or game_count < 1:
        raise ValueError("deltas must be non-empty along both dimensions")
    rng = np.random.default_rng(seed)
    search_indices = rng.integers(search_count, size=(samples, search_count))
    game_indices = rng.integers(game_count, size=(samples, game_count))
    samples_arr = deltas[search_indices[:, :, None], game_indices[:, None, :]].mean(axis=(1, 2))
    return np.quantile(samples_arr, (0.025, 0.975)).tolist()


def init_worker() -> None:
    """Suppress per-step info logs in evaluation workers."""
    logging.getLogger().setLevel(logging.WARNING)


def make_agent(policy: Policy) -> BaseAgent:
    """Construct the agent instance corresponding to a policy."""
    if policy.name == "dummy":
        return DummyAgent(seed=DUMMY_SEED)
    if policy.name == "scripted":
        return ScriptedAgent()
    if policy.name == "manual":
        return WeightedAgent(policy.weights or Weights())
    if policy.weights is None:
        raise ValueError(f"Policy {policy.name!r} requires weights")
    return WeightedAgent(policy.weights)


def run_trial(task: tuple[Policy, int, int]) -> dict[str, Any]:
    """Run one policy on one game seed and format the 12-column episode record."""
    policy, game_seed, max_steps = task
    agent = make_agent(policy)
    result = (
        run_episode_sync(agent, game_seed, max_steps)
        if hasattr(agent, "select_action")
        else asyncio.run(run_episode(agent, game_seed, max_steps))
    )
    return {
        "policy": policy.name,
        "search_seed": policy.search_seed,
        "agent_seed": DUMMY_SEED if policy.name == "dummy" else None,
        "max_steps": max_steps,
        **asdict(result),
        "life_lost_steps": ";".join(str(step) for step in result.life_lost_steps),
    }


def _collect_phase_rows(
    name: str,
    results: Iterable[dict[str, Any]],
    policy_count: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in results:
        rows.append(row)
        if policy_count and len(rows) % policy_count == 0:
            print(f"{name}: completed seed {row['game_seed']}", flush=True)
    return rows


def run_phase(
    name: str,
    policies: Sequence[Policy],
    seeds: Sequence[int],
    step_limit: int,
    workers: int,
) -> list[dict[str, Any]]:
    """Run all policies on all seeds in-process or with a worker pool."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    tasks = [(policy, seed, step_limit) for seed in seeds for policy in policies]
    if not tasks:
        return []
    if workers == 1:
        init_worker()
        return _collect_phase_rows(name, map(run_trial, tasks), len(policies))
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as executor:
        return _collect_phase_rows(name, executor.map(run_trial, tasks), len(policies))
