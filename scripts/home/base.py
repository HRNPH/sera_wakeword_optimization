"""Controller interface: anything that can turn a device on or off.

Add a new backend by implementing Controller and registering it in registry.py.
The assistant and the intent model only ever see Device objects and set_power().
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Device:
    """One thing the assistant can switch."""
    name: str        # what you say: "bedroom lamp"
    entity_id: str   # backend id: "light.bedroom_lamp" or "mock.bedroom"
    domain: str = '' # "light", "switch", ... for backends that need it


class Controller(Protocol):
    """Minimal surface. Keep it small so new backends are cheap."""

    def list_devices(self) -> list[Device]:
        """Everything the assistant is allowed to control."""
        ...

    def set_power(self, device: Device, on: bool) -> bool:
        """Turn it on or off. True if the backend accepted the command."""
        ...

    def is_on(self, device: Device) -> bool | None:
        """Current state, or None if the backend cannot say."""
        ...
