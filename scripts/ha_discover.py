#!/usr/bin/env python3
"""List what Home Assistant exposes, and write devices.json from it.

    python scripts/ha_discover.py              # show everything controllable
    python scripts/ha_discover.py --write      # write devices.json
    python scripts/ha_discover.py --english --write   # translate names, drop duplicates

Needs HA_TOKEN (or ~/.ha_token) and HA_URL (default https://homeassistant.app.magika).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from home.homeassistant import HomeAssistantController

# the speech recogniser is English-only, so Thai room names need a spoken alias
THAI = {
    'ห้องนอน': 'bedroom',
    'ห้องนั่งเล่น': 'living room',
    'ห้องกินข้าว': 'dining room',
    'หน้าห้องน้ำ': '',
    'ติดระเบียง': '',
    'ห้องน้ำ': 'bathroom',
    'หน้าต่าง': 'window',
    'หัวเตียง': 'headboard',
}


def english_name(name: str) -> str:
    base = name.split('|')[0].strip()          # drop "| TuyaLocal" and friends
    for th, en in THAI.items():
        base = base.replace(th, en)
    return ' '.join(base.split())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write', action='store_true', help='write devices.json')
    p.add_argument('--pick', nargs='*', help='only keep devices whose name contains one of these')
    p.add_argument('--english', action='store_true',
                   help='translate known room words and skip integration duplicates')
    p.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'devices.json'))
    a = p.parse_args()

    controller = HomeAssistantController()
    devices = controller.list_devices()

    if a.english:
        devices = [d for d in devices if '|' not in d.name]     # "x | TuyaLocal" duplicates
        devices = [d.__class__(name=english_name(d.name), entity_id=d.entity_id, domain=d.domain)
                   for d in devices]

    if a.pick:
        wanted = [w.lower() for w in a.pick]
        devices = [d for d in devices if any(w in d.name.lower() for w in wanted)]

    if not devices:
        raise SystemExit('no lights or switches found')

    for d in devices:
        print(f'{d.entity_id:46s} {d.name}')
    print(f'\n{len(devices)} device(s)')

    if a.write:
        payload = {'controller': 'ha',
                   'url': controller.url,
                   'devices': [{'name': d.name, 'entity_id': d.entity_id} for d in devices]}
        with open(a.out, 'w') as f:
            json.dump(payload, f, indent=2)
            f.write('\n')
        print('wrote', a.out)


if __name__ == '__main__':
    main()
