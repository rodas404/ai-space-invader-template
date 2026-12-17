"""Simulate one Space Invaders episode and report the results."""

import argparse
import asyncio
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agents.base_agent import BaseAgent
from agents.dummy_agent import DummyAgent
from agents.scripted_agent import ScriptedAgent
from agents.weighted_agent import WeightedAgent, load_weights
from server.logic import SpaceInvaders

DEFAULT_FPS = 30


@dataclass
class EpisodeResult:
    game_seed: int
    score: int
    waves_cleared: int
    lives_lost: int
    steps: int
    stop_reason: str
    first_life_lost_step: int | None = None
    life_lost_steps: tuple[int, ...] = ()


def _validate_episode_args(max_steps: int, fps: int) -> None:
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if fps < 1:
        raise ValueError("fps must be at least 1")


def _reset_agent(agent: Any) -> None:
    if hasattr(agent, "reset"):
        agent.reset()


def apply_action(
    game: SpaceInvaders,
    state: dict[str, Any],
    action: dict[str, Any] | None,
    step: int,
) -> None:
    """Validate and apply one agent action to the simulation."""
    if action is None:
        return
    if action not in state["valid_actions"]:
        raise ValueError(f"Invalid action at step {step}: {action}")

    action_type = action.get("action")
    if action_type == "move":
        game.move_player(action["direction"])
    elif action_type == "shoot":
        game.shoot_laser()
    else:
        raise ValueError(f"Unknown action type at step {step}: {action_type}")


def _build_result(
    game: SpaceInvaders,
    game_seed: int,
    initial_lives: int,
    steps_taken: int,
    life_lost_steps: list[int],
) -> EpisodeResult:
    return EpisodeResult(
        game_seed=game_seed,
        score=game.score,
        waves_cleared=game.wave - 1,
        lives_lost=initial_lives - game.lives,
        steps=steps_taken,
        stop_reason="game_over" if game.game_over else "max_steps",
        first_life_lost_step=life_lost_steps[0] if life_lost_steps else None,
        life_lost_steps=tuple(life_lost_steps),
    )


async def run_episode(
    agent: BaseAgent,
    game_seed: int,
    max_steps: int = 3600,
    *,
    fps: int = DEFAULT_FPS,
) -> EpisodeResult:
    """Simulate a seeded game asynchronously until game over or the step limit."""
    _validate_episode_args(max_steps, fps)
    _reset_agent(agent)

    game = SpaceInvaders(seed=game_seed, fps=fps)
    initial_lives = game.lives
    dt = 1 / game.fps
    lives_before = initial_lives
    life_lost_steps: list[int] = []
    steps_taken = 0

    for step in range(1, max_steps + 1):
        state = game.get_state()
        agent.current_state = state
        action = await agent.deliberate()
        apply_action(game, state, action, step)

        game.update(dt)
        life_lost_steps.extend([step] * (lives_before - game.lives))
        lives_before = game.lives
        steps_taken = step

        if game.game_over:
            break

    return _build_result(game, game_seed, initial_lives, steps_taken, life_lost_steps)


def run_episode_sync(
    agent: Any,
    game_seed: int,
    max_steps: int = 3600,
    *,
    fps: int = DEFAULT_FPS,
) -> EpisodeResult:
    """Simulate a seeded game synchronously using ``agent.select_action(state)``."""
    _validate_episode_args(max_steps, fps)
    _reset_agent(agent)

    game = SpaceInvaders(seed=game_seed, fps=fps)
    initial_lives = game.lives
    dt = 1 / game.fps
    lives_before = initial_lives
    life_lost_steps: list[int] = []
    steps_taken = 0

    for step in range(1, max_steps + 1):
        state = game.get_state()
        action = agent.select_action(state)
        apply_action(game, state, action, step)

        game.update(dt)
        life_lost_steps.extend([step] * (lives_before - game.lives))
        lives_before = game.lives
        steps_taken = step

        if game.game_over:
            break

    return _build_result(game, game_seed, initial_lives, steps_taken, life_lost_steps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an agent for one episode.")
    parser.add_argument("--agent", choices=["dummy", "scripted", "weighted"], default="dummy")
    parser.add_argument("--game-seed", type=int, default=42)
    parser.add_argument("--agent-seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=3600)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--weights", type=Path, help="JSON weights for the weighted agent.")
    args = parser.parse_args()

    if args.game_seed < 0:
        parser.error("--game-seed must be nonnegative")
    if args.agent_seed < 0:
        parser.error("--agent-seed must be nonnegative")
    if args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    if args.fps < 1:
        parser.error("--fps must be at least 1")
    if args.weights and args.agent != "weighted":
        parser.error("--weights requires --agent weighted")

    logging.getLogger().setLevel(logging.WARNING)

    agent: BaseAgent
    if args.agent == "dummy":
        agent = DummyAgent(seed=args.agent_seed)
    elif args.agent == "scripted":
        agent = ScriptedAgent()
    else:
        agent = WeightedAgent(load_weights(args.weights)) if args.weights else WeightedAgent()

    result = (
        run_episode_sync(agent, args.game_seed, args.max_steps, fps=args.fps)
        if hasattr(agent, "select_action")
        else asyncio.run(run_episode(agent, args.game_seed, args.max_steps, fps=args.fps))
    )

    summary: dict[str, Any] = {
        "agent": args.agent,
        "max_steps": args.max_steps,
        "fps": args.fps,
        **asdict(result),
    }
    if args.agent == "dummy":
        summary["agent_seed"] = args.agent_seed
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
