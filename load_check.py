"""Local-only bounded test. Starts a dedicated Uvicorn instance on loopback."""
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, sleep
from urllib.request import Request, urlopen


def main():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(32)
    env = dict(os.environ, SIGNALSHIFT_KEY=key, DRIFT_DB=":memory:")
    env.pop("SIGNALSHIFT_POSTGRES_URL", None)
    service = subprocess.Popen([sys.executable,'-m','uvicorn','api:app','--host','127.0.0.1',
        '--port',str(port),'--no-access-log'],cwd=Path(__file__).parent,env=env)
    def call(route,body=None):
        req = Request(f'http://127.0.0.1:{port}/'+route,data=body,
                      headers={'Content-Type':'application/json','X-API-Key':key})
        with urlopen(req,timeout=8) as resp:
            return json.load(resp)
    try:
        for _ in range(100):
            if service.poll() is not None:
                raise RuntimeError('Service exited')
            try:
                code = call('health')['contexts'][0]
                break
            except OSError:
                sleep(.1)
        else:
            raise TimeoutError()
        def one(i):
            start = perf_counter()
            result = call('predict',json.dumps(dict(recency_bin=i%4,context_code=code)).encode())
            assert 0<result['probability']<1
            return (perf_counter()-start)*1000
        start = perf_counter()
        with ThreadPoolExecutor(8) as pool:
            times = sorted(pool.map(one,range(1000)))
        duration = perf_counter()-start
        stats = call('drift')['methods']['Weighted']
        assert stats['samples']==1000 and stats['status']=='alert'
        print(f'1000 OK, 8 workers, {1000/duration:.1f} requests/s, p50 {times[499]:.1f} ms, p95 {times[949]:.1f} ms, p99 {times[989]:.1f} ms')
    finally:
        service.terminate()
        service.wait(timeout=10)


if __name__=='__main__':
    main()
