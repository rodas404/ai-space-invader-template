"""Choose actions using a weighted sum of four game features."""

import argparse
import asyncio
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from agents.base_agent import BaseAgent

DEFAULT_SERVER_URI = "ws://localhost:8765/ws"


def _validate_weight(name: str, value: Any) -> float:
    """Ensure a weight is a finite non-negative real number and return it as a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Weight {name!r} must be a real number, got {type(value).__name__}: {value!r}")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(f"Weight {name!r} must be finite, got {value!r}") from exc
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"Weight {name!r} must be finite and >= 0.0, got {value!r}")
    return numeric


@dataclass(frozen=True)
class Weights:
    """Non-negative weights for the four linear action-scoring features."""

    danger: float = 8.0
    shoot_opportunity: float = 2.0
    alignment: float = 1.0
    movement_cost: float = 0.35

    def __post_init__(self) -> None:
        for field in fields(self):
            _validate_weight(field.name, getattr(self, field.name))


def load_weights(path: Path) -> Weights:
    """Load and validate action weights from a JSON object file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object of weights in {path}, got {type(raw).__name__}")

    weight_names = [field.name for field in fields(Weights)]
    expected = set(weight_names)
    actual = set(raw)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        problems = []
        if missing:
            problems.append(f"missing {missing}")
        if extra:
            problems.append(f"unexpected {extra}")
        raise ValueError(f"Invalid weight keys in {path}: {'; '.join(problems)}")

    coerced = {name: _validate_weight(name, raw[name]) for name in weight_names}
    return Weights(**coerced)


class WeightedAgent(BaseAgent):
    """Select actions by scoring valid moves and shots with configurable feature weights."""

    def __init__(self, weights: Weights | None = None, server_uri: str = DEFAULT_SERVER_URI) -> None:
        super().__init__(server_uri)
        self.weights = weights if weights is not None else Weights()
        self.dive_targets: dict[int, float] = {}

    def reset(self) -> None:
        """Clear tracked dive targets between episodes."""
        self.dive_targets.clear()

    def select_action(self, state: dict[str, Any] | None) -> dict[str, Any] | None:
        """Track diving aliens and choose the highest-scoring valid action or wait."""
        if not state or state["game_over"] or not state["aliens"]:
            self.reset()
            return None

        player_x = state["player_x"]
        aliens = state["aliens"]
        threats = [alien for alien in aliens if alien["is_diving"] and alien["y"] <= 3]
        self.dive_targets = {
            alien["index"]: self.dive_targets.get(alien["index"], player_x)
            for alien in threats
        }

        def target_distance(x: float) -> float:
            return min(abs(x - alien["x"]) for alien in aliens)

        current_distance = target_distance(player_x)

        def score(action: dict[str, Any] | None) -> float:
            """Rate a candidate action using the four weighted features."""
            candidate = action or {}
            direction = candidate.get("direction")
            step = {"WEST": -1, "EAST": 1}.get(direction, 0)
            next_x = player_x + step
            danger = 0.0
            for alien in threats:
                target_x = self.dive_targets[alien["index"]]
                distance = min(abs(next_x - target_x), abs(next_x - alien["x"]))
                proximity = max(0.0, 1.0 - distance / 1.5)
                danger = max(danger, proximity / (1.0 + alien["y"]))

            shoot_opportunity = 0.0
            if candidate.get("action") == "shoot":
                shoot_opportunity = max(0.0, 1.0 - current_distance / 0.8)

            alignment = 0.0 if step == 0 else current_distance - target_distance(next_x)
            return (
                -self.weights.danger * danger
                + self.weights.shoot_opportunity * shoot_opportunity
                + self.weights.alignment * alignment
                - self.weights.movement_cost * abs(step)
            )

        return max([None, *state["valid_actions"]], key=score)

    async def deliberate(self) -> dict[str, Any] | None:
        """Return the synchronously selected action for the current state."""
        return self.select_action(self.current_state)


def main() -> None:
    """Parse command-line options and run the weighted agent."""
    parser = argparse.ArgumentParser(description="Run the weighted Space Invaders agent.")
    parser.add_argument("--weights", type=Path, help="JSON file containing the action weights.")
    parser.add_argument("--uri", "-u", type=str, default=DEFAULT_SERVER_URI, help="Server WebSocket URI")
    args = parser.parse_args()
    weights = load_weights(args.weights) if args.weights else Weights()
    asyncio.run(WeightedAgent(weights, server_uri=args.uri).run())


if __name__ == "__main__":
    main()
