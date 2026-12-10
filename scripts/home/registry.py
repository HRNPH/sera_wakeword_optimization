"""Pick a backend, and read any pinned device list.

devices.json is optional. With only a controller set, the assistant uses whatever
the backend reports live (see live.py):

    {"controller": "ha", "url": "https://homeassistant.app.magika"}

Pin specific devices when you want fixed spoken names:

    {"controller": "ha", "devices": [{"name": "bedroom lamp", "entity_id": "light.x"}]}
"""

import json
import os

from .base import Device
from .mock import MockController

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'devices.json')


def load_config(path: str | None = None) -> dict:
    path = path or os.environ.get('SERA_DEVICES') or DEFAULT_PATH
    if not os.path.exists(path):
        return {'controller': 'mock', 'devices': []}
    with open(path) as f:
        return json.load(f)


def pinned_devices(config: dict) -> list[Device]:
    """Devices the config names explicitly. Empty means "ask the backend"."""
    return [Device(d['name'], d['entity_id'], d['entity_id'].split('.')[0])
            for d in config.get('devices', [])]


def build_controller(config: dict | None = None, override: str | None = None):
    config = config or load_config()
    kind = override or config.get('controller', 'mock')
    if kind == 'mock':
        return MockController(pinned_devices(config) or None)

    from .homeassistant import HomeAssistantController
    return HomeAssistantController(url=config.get('url'), insecure=config.get('insecure'))
