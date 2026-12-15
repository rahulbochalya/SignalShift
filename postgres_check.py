"""Run against a disposable local PostgreSQL cluster only."""
from pathlib import Path
import json
import tempfile
import pgserver
from drift import Monitor

def main():
    data = json.loads(Path(__file__).with_name('transfer.json').read_text())
    with tempfile.TemporaryDirectory() as folder:
        with pgserver.get_server(Path(folder)) as server:
            a = Monitor(data,server.get_uri())
            assert a.remote
            for _ in range(10):
                a.record('Weighted',1,2)
            assert a.snapshot()['write_errors']==0
            a.db.close()
            b = Monitor(data,server.get_uri())
            assert b.snapshot()['methods']['Weighted']['samples']==10
            b.record('Weighted',1,2)
            assert a.snapshot()['methods']['Weighted']['samples']==11
            a.db.close()
            b.db.close()
    print('PostgreSQL persistence and cross-connection counts passed.')

if __name__=='__main__':
    main()
