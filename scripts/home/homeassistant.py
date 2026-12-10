"""Home Assistant REST backend.

    token : $HA_TOKEN, or ~/.ha_token
    url   : $HA_URL, default https://homeassistant.app.magika
    verify: $HA_INSECURE=1 skips certificate checks (homelab CA)

Only lights and switches are exposed, so the assistant cannot switch anything
unexpected.
"""

import json
import os
import ssl
import urllib.error
import urllib.request

from .base import Device
from .naming import is_duplicate, speakable

DOMAINS = ('light', 'switch')


class HomeAssistantController:
    def __init__(self, url: str | None = None, token: str | None = None,
                 insecure: bool | None = None):
        self.url = (url or os.environ.get('HA_URL') or 'https://homeassistant.app.magika').rstrip('/')
        self.token = token or os.environ.get('HA_TOKEN') or self._token_from_file()
        if not self.token:
            raise SystemExit('no HA token: set HA_TOKEN or write ~/.ha_token')
        self.insecure = os.environ.get('HA_INSECURE', '0') == '1' if insecure is None else insecure
        self._ctx = ssl._create_unverified_context() if self.insecure else None
        self._devices: list[Device] | None = None

    @staticmethod
    def _token_from_file() -> str:
        path = os.path.expanduser('~/.ha_token')
        if os.path.exists(path):
            with open(path) as f:
                return f.read().strip()
        return ''

    def _request(self, method: str, path: str, body: dict | None = None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f'{self.url}{path}', data=data, method=method,
                                     headers={'Authorization': f'Bearer {self.token}',
                                              'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=10, context=self._ctx) as r:
            return json.loads(r.read() or b'{}')

    def list_devices(self) -> list[Device]:
        states = self._request('GET', '/api/states')
        return [
            Device(name=speakable(s['attributes'].get('friendly_name') or s['entity_id']),
                   entity_id=s['entity_id'],
                   domain=s['entity_id'].split('.')[0])
            for s in states
            if s['entity_id'].split('.')[0] in DOMAINS
            and not is_duplicate(s['attributes'].get('friendly_name') or '')
        ]

    def set_power(self, device: Device, on: bool) -> bool:
        domain = device.domain or device.entity_id.split('.')[0]
        service = 'turn_on' if on else 'turn_off'
        try:
            self._request('POST', f'/api/services/{domain}/{service}',
                          {'entity_id': device.entity_id})
            return True
        except urllib.error.HTTPError as e:
            print(f'   ha error {e.code}: {e.read()[:120]!r}')
            return False
        except OSError as e:
            print(f'   ha unreachable: {e}')
            return False

    def is_on(self, device: Device) -> bool | None:
        try:
            return self._request('GET', f'/api/states/{device.entity_id}')['state'] == 'on'
        except (urllib.error.HTTPError, OSError):
            return None
