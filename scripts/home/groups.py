"""Groups: "bedroom lights" instead of naming two lamps.

Home Assistant devices are named "<room> <something>" here, so a group is just a
prefix match. Add a room word here and "the kitchen lights" starts working.
"""

from .base import Device

ROOM_WORDS = ('bedroom', 'living room', 'dining room', 'kitchen', 'bathroom',
              'garage', 'office', 'garden')


def build_groups(devices: list[Device]) -> dict[str, list[Device]]:
    """Map a spoken group name to its members. Rooms with one device are skipped."""
    groups: dict[str, list[Device]] = {}
    for room in ROOM_WORDS:
        members = [d for d in devices if d.name.lower().startswith(room)]
        if len(members) > 1:
            groups[f'{room} lights'] = members
    if len(devices) > 1:
        groups['all lights'] = list(devices)
    return groups
