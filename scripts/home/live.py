"""Keep the device list in step with the backend.

Home Assistant gains and loses entities while the assistant runs. This polls in
the background and rebuilds the intent agent when the set of names changes, so a
lamp added in HA becomes controllable without a restart.
"""

import threading
import time

from . import groups as groups_mod
from . import intents


class DeviceWatcher:
    def __init__(self, controller, weights: str, generation: int = 2,
                 interval: float = 30.0, pinned: list | None = None):
        self.controller = controller
        self.weights = weights
        self.generation = generation
        self.interval = interval
        self.pinned = bool(pinned)
        self.devices = pinned or controller.list_devices()
        self.names = [d.name for d in self.devices]
        self.groups: dict[str, list] = {}
        self._rebuild()
        self._last = time.time()

    def _rebuild(self) -> None:
        self.names = [d.name for d in self.devices]
        self.groups = groups_mod.build_groups(self.devices)
        self.agent = intents.make_agent(self.names + list(self.groups),
                                        self.weights, self.generation)

    def resolve(self, name: str) -> tuple[list, str]:
        """Spoken name -> (devices to switch, label for the reply)."""
        lowered = name.lower()
        if lowered in self.groups:
            return self.groups[lowered], lowered
        for d in self.devices:
            if d.name.lower() == lowered:
                return [d], d.name
        return [], name

    def refresh_if_due(self) -> bool:
        """Poll if enough time passed. True if the device set changed."""
        if self.pinned or time.time() - self._last < self.interval:
            return False
        self._last = time.time()
        try:
            live = self.controller.list_devices()
        except Exception as e:                     # network hiccup, keep serving
            print(f'   devices: refresh failed ({e})')
            return False
        names = [d.name for d in live]
        if names == self.names:
            return False

        added = [n for n in names if n not in self.names]
        gone = [n for n in self.names if n not in names]
        self.devices = live
        self._rebuild()
        print(f'   devices: now {len(names)} ({", ".join(added) or "-"} added, '
              f'{", ".join(gone) or "-"} gone)')
        return True

    def refresh_in_background(self) -> None:
        """Poll on a timer, for when nothing else is driving the loop."""
        def loop():
            while True:
                time.sleep(self.interval)
                self.refresh_if_due()

        threading.Thread(target=loop, daemon=True).start()
