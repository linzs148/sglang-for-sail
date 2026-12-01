import os
import time
from urllib.request import urlopen

endpoints = {
    'prefill': os.environ.get('PLA_PREFILL_URL', 'http://172.17.0.87:8000') + '/health',
    'decode': os.environ.get('PLA_DECODE_URL', 'http://127.0.0.1:9000') + '/health',
    'router': os.environ.get('PLA_ROUTER_URL', 'http://127.0.0.1:18888') + '/health',
}
pending = set(endpoints)
deadline = time.monotonic() + 1800
last = None
while pending and time.monotonic() < deadline:
    for name in list(pending):
        try:
            with urlopen(endpoints[name], timeout=15) as response:
                if response.status == 200:
                    pending.remove(name)
        except Exception:
            pass
    status = 'ready=' + ','.join(sorted(set(endpoints) - pending)) + ' pending=' + ','.join(sorted(pending))
    if status != last:
        print(status, flush=True)
        last = status
    if pending:
        time.sleep(10)
if pending:
    raise SystemExit('not ready: ' + ','.join(sorted(pending)))
print('READY: all services healthy', flush=True)
