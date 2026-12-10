"""Exact rules for the phrases people actually use.

The intent model is small and wobbles on word order: "all lights off" works while
"turn off all lights" returns nothing. Group commands are worth getting right, so
they are matched here first. Anything else still goes to the model.
"""

ON_WORDS = (' turn on', ' switch on', ' on ')
OFF_WORDS = (' turn off', ' switch off', ' off ')
LIGHT_WORDS = ('light', 'lights', 'lamp', 'lamps')


def match(text: str, groups: dict[str, list]) -> tuple[str, str] | None:
    """Return (group name, "on"|"off") or None if this is not an obvious case."""
    t = ' ' + text.lower().strip() + ' '
    if not any(w in t for w in LIGHT_WORDS):
        return None

    action = None
    if any(w in t for w in OFF_WORDS):
        action = 'off'
    elif any(w in t for w in ON_WORDS):
        action = 'on'
    if action is None:
        return None

    for group in groups:
        room = group.replace(' lights', '')
        if f' {room} ' in t:
            return group, action
    if ' all ' in t or t.startswith(' all '):
        return 'all lights', action
    return None
