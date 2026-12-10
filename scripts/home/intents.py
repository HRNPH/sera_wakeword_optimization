"""The one tool the intent model gets: switch something on or off.

Choices are device names plus group names ("bedroom lights", "all lights"). They
become a fixed set at build time, which is why the agent is rebuilt when the live
device list changes - a free-text name let the model pick things that do not exist.
"""

from typing import Literal

import needle


def make_tool(choices: list[str]):
    def control_device(device: Literal[tuple(choices)], action: Literal['on', 'off']):
        """Turn something on or off. Only the listed names can be controlled."""
        # a proposal; the caller performs it, so a repeated call from the model
        # cannot apply the action twice
        return {'device': device, 'action': action}

    return needle.tool(control_device)


def make_agent(choices: list[str], weights: str, generation: int = 2):
    return needle.Needle(tools=[make_tool(choices)], generation=generation, weights=weights)
