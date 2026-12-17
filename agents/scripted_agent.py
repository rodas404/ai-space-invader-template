"""Play Space Invaders using simple dodge, shoot, and movement rules."""

import argparse
import asyncio
from typing import Any

from agents.base_agent import BaseAgent

DEFAULT_SERVER_URI = "ws://localhost:8765/ws"
TARGET_HYSTERESIS = 0.25


def _move_step(direction: str) -> int:
    return -1 if direction == "WEST" else 1


def choose_action(state: dict[str, Any], target: dict[str, Any] | None = None) -> dict[str, str] | None:
    """Prioritize dodging, shooting, then moving toward the nearest target."""
    if not state or state["game_over"] or not state["aliens"]:
        return None

    player_x = state["player_x"]
    aliens = state["aliens"]
    valid_actions = state["valid_actions"]
    moves = [action for action in valid_actions if action["action"] == "move"]
    divers = [alien for alien in aliens if alien["is_diving"] and alien["y"] <= 3]
    threats = [alien for alien in divers if abs(alien["x"] - player_x) <= 1]
    if threats and moves:
        # Dodge only the single lowest threat; intentionally preserved for baseline parity.
        threat = min(threats, key=lambda alien: alien["y"])

        def distance_after_move(move: dict[str, str]) -> float:
            return abs(player_x + _move_step(move["direction"]) - threat["x"])

        escape = max(moves, key=distance_after_move)
        if distance_after_move(escape) > abs(player_x - threat["x"]):
            return escape

    if target is None:
        target = min(aliens, key=lambda alien: abs(alien["x"] - player_x))
    offset = target["x"] - player_x
    if abs(offset) <= 0.5:
        shoot = {"action": "shoot"}
        return shoot if shoot in valid_actions else None

    direction = "WEST" if offset < 0 else "EAST"
    move = {"action": "move", "direction": direction}
    next_x = player_x + _move_step(direction)
    if any(abs(next_x - alien["x"]) <= 1 for alien in divers):
        return None
    return move if move in valid_actions else None


class ScriptedAgent(BaseAgent):
    """Rule-based baseline agent with target hysteresis across frames."""

    def __init__(self, server_uri: str = DEFAULT_SERVER_URI) -> None:
        super().__init__(server_uri)
        self.target_index: int | None = None
        self.round_state: tuple[int, int] | None = None
        self.last_elapsed: float | None = None

    def reset(self) -> None:
        """Clear tracked target and round state between episodes."""
        self.target_index = None
        self.round_state = None
        self.last_elapsed = None

    def select_action(self, state: dict[str, Any] | None) -> dict[str, str] | None:
        """Keep tracking the current target until another is clearly closer."""
        if not state or state["game_over"] or not state["aliens"]:
            self.reset()
            return None

        elapsed = state.get("elapsed_seconds")
        if elapsed is not None:
            if self.last_elapsed is not None and elapsed < self.last_elapsed:
                self.reset()
            self.last_elapsed = elapsed

        round_state = (state["wave"], state["lives"])
        aliens = state["aliens"]
        player_x = state["player_x"]
        nearest = min(aliens, key=lambda alien: abs(alien["x"] - player_x))
        target = nearest
        if round_state == self.round_state:
            current = next((alien for alien in aliens if alien["index"] == self.target_index), None)
            if (
                current is not None
                and abs(current["x"] - player_x) <= abs(nearest["x"] - player_x) + TARGET_HYSTERESIS
            ):
                target = current

        self.target_index = target["index"]
        self.round_state = round_state
        return choose_action(state, target)

    async def deliberate(self) -> dict[str, str] | None:
        """Return the synchronously selected action for the current state."""
        return self.select_action(self.current_state)


def main() -> None:
    """Parse command-line options and run the scripted agent."""
    parser = argparse.ArgumentParser(description="Run the scripted Space Invaders agent.")
    parser.add_argument("--uri", "-u", type=str, default=DEFAULT_SERVER_URI, help="Server WebSocket URI")
    args = parser.parse_args()
    asyncio.run(ScriptedAgent(server_uri=args.uri).run())


if __name__ == "__main__":
    main()
