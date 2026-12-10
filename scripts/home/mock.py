"""In-memory lamps, for testing without touching anything real."""

from .base import Device


class MockController:
    def __init__(self, devices: list[Device] | None = None):
        self._devices = devices or [
            Device('bedroom lamp', 'mock.bedroom', 'light'),
            Device('living room lamp', 'mock.living_room', 'light'),
            Device('dining room lamp', 'mock.dining_room', 'light'),
        ]
        self._state = {d.entity_id: False for d in self._devices}

    def list_devices(self) -> list[Device]:
        return list(self._devices)

    def set_power(self, device: Device, on: bool) -> bool:
        self._state[device.entity_id] = on
        return True

    def is_on(self, device: Device) -> bool | None:
        return self._state.get(device.entity_id)
