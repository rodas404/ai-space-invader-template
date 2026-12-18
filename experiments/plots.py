"""Generate figures from the saved Space Invaders experiments."""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib

if "matplotlib.pyplot" not in sys.modules and not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from agents.weighted_agent import load_weights
from experiments.common import METHODS, SEARCH_SEEDS, read_episode_csv, refuse_existing
from server.logic import SpaceInvaders


INITIAL_LIVES = 3
POLICY_ORDER = (
    "dummy",
    "scripted",
    "manual",
    "random",
    "local",
    "de",
    "random_long",
    "local_long",
    "de_long",
)
SURVIVAL_POLICIES = (
    "manual",
    "random",
    "local",
    "de",
    "random_long",
    "local_long",
    "de_long",
)
LABELS = {
    "dummy": "Dummy",
    "scripted": "Scripted",
    "manual": "Manual",
    "random": "Random",
    "local": "Local",
    "de": "DE",
    "random_long": "Random (10m)",
    "local_long": "Local (10m)",
    "de_long": "DE (10m)",
}
COLORS = {
    "dummy": "#7f8a96",
    "scripted": "#49627b",
    "manual": "#2d5064",
    "random": "#286fb4",
    "local": "#17846d",
    "de": "#974989",
    "random_long": "#5da8e6",
    "local_long": "#39b58a",
    "de_long": "#ca74bc",
}
FALLBACK_COLOR = "#5b6770"


def policy_label(name: str) -> str:
    """Return the display label for a policy name, with a clean fallback."""
    return LABELS.get(name, name.replace("_", " ").title())


def policy_color(name: str) -> str:
    """Return the palette color for a policy name, with a clean fallback."""
    return COLORS.get(name, FALLBACK_COLOR)


def _ordered_policies(names: Iterable[str], order: Sequence[str] = POLICY_ORDER) -> list[str]:
    present = set(names)
    known = [name for name in order if name in present]
    extras = sorted(present - set(order))
    return known + extras


def _plot_forest(
    ax: plt.Axes,
    comparisons: Sequence[dict[str, Any]],
    *,
    mean_key: str,
    xlabel: str,
    title: str | None = None,
) -> None:
    """Plot paired difference estimates with 95% and optional Bonferroni 95% CIs."""
    ax.axvline(0, color="#77828c", linestyle="--", linewidth=1)
    labels: list[str] = []
    has_bonferroni = False
    for index, row in enumerate(comparisons):
        name = row["policy"]
        reference = row["reference"]
        color = policy_color(name)
        bonferroni = row.get("ci95_bonferroni")
        if bonferroni is not None:
            has_bonferroni = True
            ax.plot(
                bonferroni,
                [index, index],
                color=color,
                linewidth=1.3,
                alpha=0.55,
                marker="|",
                markersize=7,
                zorder=1,
            )
        lower, upper = row["ci95"]
        ax.hlines(index, lower, upper, color=color, linewidth=3.0, zorder=2)
        ax.scatter(row[mean_key], index, color=color, s=40, zorder=3)
        labels.append(f"{policy_label(name)} − {policy_label(reference)}")

    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, loc="left", pad=22)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    legend_handles = [Line2D([], [], color="#49545e", linewidth=3.0, label="95% CI")]
    if has_bonferroni:
        legend_handles.append(
            Line2D(
                [],
                [],
                color="#49545e",
                linewidth=1.3,
                alpha=0.55,
                marker="|",
                markersize=7,
                label="Bonferroni 95% CI",
            )
        )
    legend_loc = ("lower left", (0.0, 1.01)) if title else ("lower right", (1.0, 1.01))
    ax.legend(
        handles=legend_handles,
        loc=legend_loc[0],
        bbox_to_anchor=legend_loc[1],
        ncols=len(legend_handles),
        frameon=False,
        fontsize="small",
    )


def save_figure(fig: plt.Figure, output: Path) -> None:
    with matplotlib.rc_context({"svg.hashsalt": output.stem}):
        fig.savefig(output, metadata={"Date": None})
    plt.close(fig)


def plot_evaluation(evaluation_dir: Path, output_dir: Path) -> None:
    """Compare game-seed distributions after averaging search runs within each seed."""
    groups = defaultdict(list)
    for row in read_episode_csv(evaluation_dir / "test.csv"):
        groups[row["policy"], row["game_seed"]].append(row)

    policies = _ordered_policies(name for name, _ in groups)
    seeds = sorted({seed for _, seed in groups})
    tick_labels = [policy_label(name) for name in policies]
    colors = [policy_color(name) for name in policies]
    metrics = ("score", "waves_cleared", "lives_lost")
    titles = ("Final score", "Waves cleared", "Lives lost")
    width = 12.2 if len(policies) > 6 else 11.0
    fig, axes = plt.subplots(1, 3, figsize=(width, 3.6), layout="constrained")
    for ax, metric, title in zip(axes, metrics, titles):
        values = [
            [mean(row[metric] for row in groups[name, seed]) for seed in seeds]
            for name in policies
        ]
        artists = ax.boxplot(
            values,
            tick_labels=tick_labels,
            patch_artist=True,
            medianprops={"color": "#20313d", "linewidth": 1.5},
        )
        for box, color in zip(artists["boxes"], colors):
            box.set(facecolor=color, edgecolor=color, alpha=0.45)
        ax.set_title(title, loc="left")
        ax.tick_params(axis="x", labelrotation=35)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    save_figure(fig, output_dir / "evaluation.svg")


def plot_paired_scores(evaluation_dir: Path, output_dir: Path) -> None:
    """Show the paired score differences and confidence intervals saved by the evaluator."""
    summary = json.loads((evaluation_dir / "summary.json").read_text(encoding="utf-8"))
    comparisons = summary["paired_score_differences"]
    height = max(3.2, 0.44 * len(comparisons) + 0.95)
    fig, ax = plt.subplots(figsize=(7.2, height), layout="constrained")
    _plot_forest(
        ax,
        comparisons,
        mean_key="mean_difference",
        xlabel="Mean paired score difference (95% bootstrap interval)",
    )
    save_figure(fig, output_dir / "paired_scores.svg")


def plot_training(training_dir: Path, output_dir: Path) -> None:
    """Compare best-so-far training scores, with the full range over the search seeds."""
    fig, ax = plt.subplots(figsize=(7.1, 3.65), layout="constrained")
    for method in METHODS:
        curves = []
        for seed in SEARCH_SEEDS:
            path = training_dir / method / str(seed) / "training.csv"
            with path.open(newline="", encoding="utf-8") as file:
                rows = sorted(csv.DictReader(file), key=lambda row: int(row["candidate"]))
            curves.append(np.maximum.accumulate([float(row["train_score"]) for row in rows]))

        values = np.stack(curves)
        candidates = np.arange(values.shape[1])
        color = policy_color(method)
        ax.step(candidates, values.mean(axis=0), where="post", label=policy_label(method), color=color)
        ax.fill_between(candidates, values.min(axis=0), values.max(axis=0), step="post", color=color, alpha=0.15)
    ax.set(xlabel="Proposals evaluated (0 = manual weights)", ylabel="Best training score so far")
    ax.legend(loc="lower right", title="Search method")
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)
    save_figure(fig, output_dir / "training.svg")


def plot_collision(output_dir: Path) -> None:
    """Reproduce the two sampled positions around the missed low-FPS collision."""
    game = SpaceInvaders(seed=42, fps=4)
    positions = []
    for frame in range(1, 30):
        game.update(1 / game.fps)
        if frame >= 28:
            alien = game.aliens[7]
            positions.append((alien.x, alien.y))

    fig, ax = plt.subplots(figsize=(5.7, 4.3), layout="constrained")
    ax.axhline(0, color="#77828c", linewidth=1)
    ax.add_patch(Circle((game.player_x, game.player_y), 0.8, facecolor="#286fb4", alpha=0.17,
                        label="Collision radius"))
    ax.scatter(game.player_x, game.player_y, marker="^", color="#286fb4", s=58, label="Ship", zorder=4)
    ax.plot(*zip(*positions), "o--", color="#af4f39", label="Diving alien", zorder=3)
    for frame, position in zip((28, 29), positions):
        ax.annotate(f"Frame {frame}", position, xytext=(8, 3), textcoords="offset points")
    ax.set(xlabel="Column (x)", ylabel="Height (y)", xlim=(3.9, 6.7), ylim=(-1.25, 1.45), aspect="equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save_figure(fig, output_dir / "collision.svg")


def plot_survival(evaluation_dir: Path, output_dir: Path) -> None:
    """Plot the long game seeds for the manual weights and search seed 7 of each method."""
    survival_path = evaluation_dir / "survival.csv"
    with survival_path.open(newline="", encoding="utf-8") as file:
        fieldnames = csv.DictReader(file).fieldnames or []
    if "life_lost_steps" not in fieldnames:
        raise ValueError("Regenerate survival.csv with experiments.evaluate --survival-only")
    all_rows = read_episode_csv(survival_path)
    rows = [row for row in all_rows if row["policy"] == "manual" or row["search_seed"] == 7]

    seeds = sorted({row["game_seed"] for row in rows})
    if not seeds:
        raise ValueError("No matching survival rows found for manual weights or search seed 7")
    present_policies = {row["policy"] for row in rows}
    example_policies = [name for name in SURVIVAL_POLICIES if name in present_policies]
    fig, axes = plt.subplots(1, len(seeds), figsize=(11, 3.55), sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    legend_entries: dict[str, Any] = {}
    for ax, seed in zip(axes, seeds):
        games = {row["policy"]: row for row in rows if row["game_seed"] == seed}
        for name in example_policies:
            row = games.get(name)
            if row is None:
                continue
            losses = [int(step) for step in row["life_lost_steps"].split(";") if step]
            frames = [0, *losses, row["max_steps"]]
            lives = [*range(INITIAL_LIVES, INITIAL_LIVES - 1 - len(losses), -1), INITIAL_LIVES - len(losses)]
            style = "--" if name == "manual" else "-"
            (line,) = ax.step(
                np.asarray(frames) / 1000,
                lives,
                where="post",
                label=policy_label(name),
                color=policy_color(name),
                linestyle=style,
            )
            legend_entries.setdefault(policy_label(name), line)
        ax.set(title=f"Game seed {seed}", xlabel="Frame (thousands)", yticks=list(range(INITIAL_LIVES + 1)))
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Lives remaining")
    fig.legend(legend_entries.values(), legend_entries.keys(), loc="outside lower center", ncols=4)
    fig.suptitle("Long games with manual weights and trained weights from search seed 7")
    save_figure(fig, output_dir / "survival.svg")


def plot_survival_holdout(survival_dir: Path, output_dir: Path) -> None:
    """Plot held-out 60-minute survival summary bars and paired survival differences."""
    summary = json.loads((survival_dir / "summary.json").read_text(encoding="utf-8"))
    policies_data = summary["policies"]
    policies = _ordered_policies(policies_data)
    limit_minutes = summary["max_steps"] / (summary["fps"] * 60)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.5, 4.0), layout="constrained")

    means = [float(policies_data[name]["restricted_mean_survival_minutes"]) for name in policies]
    colors = [policy_color(name) for name in policies]
    y_positions = np.arange(len(policies))
    ax_left.barh(y_positions, means, color=colors, alpha=0.82, height=0.66)
    ax_left.axvline(
        limit_minutes,
        color="#77828c",
        linestyle="--",
        linewidth=1,
        label=f"{limit_minutes:g}m limit",
    )
    max_x = max(limit_minutes, *means, 1.0)
    for y_pos, name, value in zip(y_positions, policies, means):
        entry = policies_data[name]
        annotation = f"{value:.1f}m ({entry['reached_limit']}/{entry['games']})"
        ax_left.text(
            value + max_x * 0.015,
            y_pos,
            annotation,
            va="center",
            ha="left",
            fontsize=8.5,
            color="#20313d",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.2},
        )
    ax_left.set_yticks(y_positions, [policy_label(name) for name in policies])
    ax_left.invert_yaxis()
    ax_left.set_xlim(0, max_x * 1.33)
    ax_left.set_xlabel("Restricted mean survival (minutes)")
    ax_left.set_title(f"Held-out survival ({limit_minutes:g}m limit)", loc="left", pad=22)
    ax_left.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, fontsize="small")
    ax_left.grid(axis="x", alpha=0.25)
    ax_left.set_axisbelow(True)

    _plot_forest(
        ax_right,
        summary["paired_survival_differences"],
        mean_key="mean_difference_minutes",
        xlabel="Mean paired survival difference (minutes)",
        title="Paired survival differences",
    )
    save_figure(fig, output_dir / "survival_holdout.svg")


def _parse_replication_summary(
    summary: dict[str, Any],
) -> tuple[list[int], set[int], dict[int, float], str, str, str]:
    """Normalize extended and original random-replication summary schemas for plotting."""
    if "combined_pairs" in summary and "new_pairs" in summary:
        combined = summary["combined_pairs"]
        new_pairs = summary["new_pairs"]
        seeds = [int(seed) for seed in combined["search_seeds"]]
        block2_seeds = {int(seed) for seed in new_pairs["search_seeds"]}
        block1_seeds = set(seeds) - block2_seeds
        seeds = [seed for seed in seeds if seed in block1_seeds] + [seed for seed in seeds if seed not in block1_seeds]
        values = {int(seed): float(val) for seed, val in combined["difference_minutes_by_search_seed"].items()}
        b2_lo, b2_hi = new_pairs["ci95"]
        comb_lo, comb_hi = combined["ci95"]
        subtitle = (
            f"Block 2 (n={len(block2_seeds)}): {new_pairs['mean_difference_minutes']:+.1f}m "
            f"[95% CI {b2_lo:.1f}, {b2_hi:.1f}]   |   "
            f"Combined (n={len(seeds)}): {combined['mean_difference_minutes']:+.1f}m "
            f"[95% CI {comb_lo:.1f}, {comb_hi:.1f}]"
        )
        return (
            seeds,
            block1_seeds,
            values,
            f"Block 1 (n={len(block1_seeds)})",
            f"Block 2 (n={len(block2_seeds)})",
            subtitle,
        )
    if "mean_differences_by_search_seed" in summary:
        by_seed = summary["mean_differences_by_search_seed"]
        group1_seeds = {int(seed) for seed in summary.get("original_search_seeds", ())}
        group2_seeds = [int(seed) for seed in summary.get("replication_search_seeds", ())]
        ordered = [int(seed) for seed in summary.get("original_search_seeds", ())] + group2_seeds
        extra = sorted(int(seed) for seed in by_seed if int(seed) not in set(ordered))
        seeds = ordered + extra
        values = {int(seed): float(entry["survival_minutes"]) for seed, entry in by_seed.items()}
        primary = summary.get("primary_replication_survival")
        parts: list[str] = []
        if primary is not None:
            lo, hi = primary["ci95"]
            parts.append(
                f"Replication (n={len(group2_seeds)}): {primary['mean_difference_minutes']:+.1f}m "
                f"[95% CI {lo:.1f}, {hi:.1f}]"
            )
        if "all_runs_mean_survival_difference_minutes" in summary:
            parts.append(
                f"All runs (n={len(seeds)}): {summary['all_runs_mean_survival_difference_minutes']:+.1f}m"
            )
        return (
            seeds,
            group1_seeds,
            values,
            f"Original (n={len(group1_seeds)})",
            f"Replication (n={len(seeds) - len(group1_seeds)})",
            "   |   ".join(parts),
        )
    raise ValueError("Unsupported random replication summary schema")


def plot_random_replication(replication_dir: Path, output_dir: Path) -> None:
    """Plot per-search-seed survival differences (long - short) for random-search replication."""
    summary = json.loads((replication_dir / "summary.json").read_text(encoding="utf-8"))
    seeds, group1_seeds, values, group1_label, group2_label, subtitle = _parse_replication_summary(summary)

    group1_color = "#5b6770"
    group2_color = policy_color("random")
    deltas = [values[seed] for seed in seeds]
    min_delta = min(0.0, *deltas)
    max_delta = max(0.0, *deltas)
    span = max(max_delta - min_delta, 10.0)
    x_min = min_delta - span * 0.16
    x_max = max_delta + span * 0.17

    fig, ax = plt.subplots(figsize=(8.2, max(4.2, 0.27 * len(seeds) + 1.35)), layout="constrained")
    ax.axvspan(x_min, 0, color="#af4f39", alpha=0.04, zorder=0)
    ax.axvline(0, color="#77828c", linestyle="--", linewidth=1, zorder=1)
    if group1_seeds and len(group1_seeds) < len(seeds):
        ax.axhline(len(group1_seeds) - 0.5, color="#cbd2d9", linestyle=":", linewidth=1.2, zorder=1)

    has_ties = False
    for index, seed in enumerate(seeds):
        delta = values[seed]
        color = group1_color if seed in group1_seeds else group2_color
        if abs(delta) < 1e-9:
            has_ties = True
            ax.scatter(0.0, index, facecolor="white", edgecolor=color, linewidth=1.8, s=50, zorder=3)
            ax.text(span * 0.02, index, "0.0m (tie)", va="center", ha="left", fontsize=8.5, color="#5b6770")
        else:
            ax.hlines(index, 0.0, delta, color=color, linewidth=2.2, zorder=2)
            ax.scatter(delta, index, color=color, s=44, zorder=3)
            offset = span * 0.02
            if delta > 0:
                ax.text(delta + offset, index, f"+{delta:.1f}m", va="center", ha="left", fontsize=8.5, color="#20313d")
            else:
                ax.text(delta - offset, index, f"{delta:.1f}m", va="center", ha="right", fontsize=8.5, color="#8a2c2c")

    ax.set_yticks(range(len(seeds)), [str(seed) for seed in seeds])
    ax.invert_yaxis()
    ax.set_xlim(x_min, x_max)
    ax.set(xlabel="Paired survival difference: long − short (minutes)", ylabel="Search seed")
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=9.5, color="#49545e")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    legend_handles = [
        Line2D([], [], color=group1_color, marker="o", linewidth=2.2, markersize=6, label=group1_label),
        Line2D([], [], color=group2_color, marker="o", linewidth=2.2, markersize=6, label=group2_label),
    ]
    if has_ties:
        legend_handles.append(
            Line2D(
                [],
                [],
                color="#49545e",
                marker="o",
                markerfacecolor="white",
                markeredgewidth=1.6,
                linestyle="None",
                markersize=6,
                label="Tie (0.0m)",
            )
        )
    fig.legend(handles=legend_handles, loc="outside lower center", ncols=len(legend_handles), frameon=False)
    fig.suptitle("Random-search replication: paired survival difference (10m − 2m)")
    save_figure(fig, output_dir / "random_replication.svg")


def plot_weight_swap(
    swap_dir: Path,
    output_dir: Path,
    training_dir: Path = Path("results/training"),
    long_training_dir: Path = Path("results/training_long"),
) -> None:
    """Plot the survival effect of swapping each weight, with one panel per search seed."""
    summary = json.loads((swap_dir / "summary.json").read_text(encoding="utf-8"))
    names = {"danger": "Danger", "shoot_opportunity": "Shoot", "movement_cost": "Movement cost"}
    color = policy_color("random")
    search_seeds = summary["search_seeds"]

    fig, axes = plt.subplots(
        1, len(search_seeds), figsize=(11.5, 3.4), sharex=True, squeeze=False, layout="constrained"
    )
    for ax, search_seed in zip(axes[0], search_seeds):
        short = load_weights(training_dir / "random" / str(search_seed) / "weights.json")
        long = load_weights(long_training_dir / "random" / str(search_seed) / "weights.json")
        effects = [row for row in summary["effects"] if row["search_seed"] == search_seed]
        labels = []
        ax.axvline(0, color="#77828c", linestyle="--", linewidth=1)
        for index, row in enumerate(effects):
            name = row["effect"]
            ax.plot(
                row["ci95_bonferroni"], [index, index], color=color, linewidth=1.3, alpha=0.55,
                marker="|", markersize=7, zorder=1,
            )
            ax.hlines(index, *row["ci95"], color=color, linewidth=3.0, zorder=2)
            ax.scatter(row["mean_difference_minutes"], index, color=color, s=40, zorder=3)
            ax.annotate(
                f"{row['mean_difference_minutes']:+.1f}", (row["mean_difference_minutes"], index),
                xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color="#20313d",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.6},
            )
            labels.append(
                f"{names[name]}\n{getattr(short, name):.2f} → {getattr(long, name):.2f}"
                if name in names
                else "Danger ×\nmovement cost"
            )
        ax.set_yticks(range(len(labels)), labels, fontsize=8.5)
        ax.set_ylim(len(labels) - 0.5, -0.6)
        ax.set_title(f"Search seed {search_seed}", loc="left")
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    fig.supxlabel("Change in mean survival (minutes)", fontsize=10)
    fig.legend(
        handles=[
            Line2D([], [], color="#49545e", linewidth=3.0, label="95% CI"),
            Line2D([], [], color="#49545e", linewidth=1.3, alpha=0.55, marker="|", markersize=7,
                   label="Bonferroni 95% CI"),
        ],
        loc="outside upper right", ncols=2, frameon=False, fontsize="small",
    )
    save_figure(fig, output_dir / "weight_swap.svg")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the report figures (requires Matplotlib 3.9+).")
    parser.add_argument("--training-dir", type=Path, default=Path("results/training"))
    parser.add_argument("--evaluation-dir", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--survival-holdout-dir", type=Path, default=Path("results/survival_holdout"))
    parser.add_argument("--replication-dir", type=Path, default=Path("results/random_replication_extended/evaluation"))
    parser.add_argument("--long-training-dir", type=Path, default=Path("results/training_long"))
    parser.add_argument("--weight-swap-dir", type=Path, default=Path("results/weight_swap"))
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing figures in --output-dir.")
    args = parser.parse_args()

    if args.output_dir.exists() and not args.output_dir.is_dir():
        parser.error(f"--output-dir exists and is not a directory: {args.output_dir}")
    output_paths = [
        args.output_dir / name
        for name in ("evaluation.svg", "paired_scores.svg", "training.svg", "collision.svg", "survival.svg")
    ]
    if (args.survival_holdout_dir / "summary.json").is_file():
        output_paths.append(args.output_dir / "survival_holdout.svg")
    if (args.replication_dir / "summary.json").is_file():
        output_paths.append(args.output_dir / "random_replication.svg")
    if (args.weight_swap_dir / "summary.json").is_file():
        output_paths.append(args.output_dir / "weight_swap.svg")
    if not args.overwrite:
        refuse_existing(parser, output_paths)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_evaluation(args.evaluation_dir, args.output_dir)
    plot_paired_scores(args.evaluation_dir, args.output_dir)
    plot_training(args.training_dir, args.output_dir)
    plot_collision(args.output_dir)
    plot_survival(args.evaluation_dir, args.output_dir)
    if (args.survival_holdout_dir / "summary.json").is_file():
        plot_survival_holdout(args.survival_holdout_dir, args.output_dir)
    if (args.replication_dir / "summary.json").is_file():
        plot_random_replication(args.replication_dir, args.output_dir)
    if (args.weight_swap_dir / "summary.json").is_file():
        plot_weight_swap(args.weight_swap_dir, args.output_dir, args.training_dir, args.long_training_dir)
    print(f"Figures saved to {args.output_dir}")


if __name__ == "__main__":
    main()
