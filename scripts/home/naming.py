"""Spoken names.

The speech recogniser is English-only, so a Home Assistant entity called
"ห้องนอน 1 หน้าต่าง" has to be reachable by an English phrase. Add entries here
for any language your entities are named in.
"""

THAI = {
    'ห้องนอน': 'bedroom',
    'ห้องนั่งเล่น': 'living room',
    'ห้องกินข้าว': 'dining room',
    'หน้าห้องน้ำ': '',
    'ติดระเบียง': '',
    'ห้องน้ำ': 'bathroom',
    'หน้าต่าง': 'window',
    'หัวเตียง': 'headboard',
    'โคมไฟ': 'lamp',
}


def speakable(name: str) -> str:
    """Short English alias for an entity name."""
    base = name.split('|')[0].strip()      # drop "| TuyaLocal" and friends
    for native, english in THAI.items():
        base = base.replace(native, english)
    return ' '.join(base.split())


def is_duplicate(name: str) -> bool:
    """Entities reported by two integrations at once double up in the list."""
    return '|' in name
