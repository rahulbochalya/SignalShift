"""Hourly aggregate monitoring for one SignalShift instance."""
import hashlib
import json
import math
import sqlite3
from contextlib import contextmanager
from threading import Lock
from time import time


class Monitor:
    minimum = 1000
    threshold = 0.15

    def __init__(self, data, path=":memory:"):
        self.lock = Lock()
        self.version = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        self.remote = str(path).startswith(("postgresql://", "postgres://"))
        if self.remote:
            import psycopg
            self._driver = psycopg
            self._dsn = path
            self.db = None
            self._errors = (psycopg.Error,)
        else:
            self.db = sqlite3.connect(path, check_same_thread=False, timeout=0.2)
            self._errors = (sqlite3.Error,)
        with self.transaction() as execute:
            execute("""CREATE TABLE IF NOT EXISTS counts (
                version TEXT, hour INTEGER, method TEXT, cell INTEGER, n INTEGER,
                PRIMARY KEY(version,hour,method,cell))""")
        self.errors = 0
        self.weights = [n for row in data["support"] for n in row]
        self.width = len(data["codes"])
        self.scores = {}
        for method, w in data["models"].items():
            self.scores[method] = [
                1 / (1 + math.exp(-(w[0] + w[i+1] + w[j+6])))
                for i in range(len(data["bins"])) for j in range(self.width)
            ]

    @contextmanager
    def transaction(self):
        if not self.remote:
            with self.db:
                yield self.db.execute
            return
        if self.db is not None and not self.db.closed:
            try:
                self.db.execute("SELECT 1")
            except self._errors:
                self.db.close()
        if self.db is None or self.db.closed:
            self.db = self._driver.connect(self._dsn, connect_timeout=8,
                                           prepare_threshold=None, autocommit=True)
        def execute(sql, values=()):
            # Static queries only. Values always travel as bound parameters.
            return self.db.execute(sql.replace("counts", "signalshift_counts")
                                   .replace("?", "%s"), values)
        try:
            with self.db.transaction():
                yield execute
        except self._errors:
            self.db.close()
            raise

    def record(self, method, i, j):
        hour = int(time() // 3600)
        with self.lock:
            try:
                with self.transaction() as execute:
                    execute("DELETE FROM counts WHERE hour < ?", (hour-23,))
                    execute("""INSERT INTO counts VALUES(?,?,?,?,1)
                         ON CONFLICT(version,hour,method,cell) DO UPDATE SET n=counts.n+1""",
                         (self.version, hour, method, i*self.width+j))
            except self._errors:
                self.errors += 1

    def snapshot(self):
        hour = int(time() // 3600)
        observed = {k: [0]*len(self.weights) for k in self.scores}
        with self.lock:
            with self.transaction() as execute:
                rows = execute("""SELECT method,cell,SUM(n) FROM counts
                WHERE version=? AND hour BETWEEN ? AND ? GROUP BY method,cell""",
                (self.version, hour-23, hour)).fetchall()
            errors = self.errors
        for method, cell, count in rows:
            observed[method][cell] = count
        results = {}
        total = sum(self.weights)
        for method, counts in observed.items():
            n = sum(counts)
            scores = self.scores[method]
            ref = sum(v*w for v,w in zip(scores,self.weights))/total
            mean = sum(v*c for v,c in zip(scores,counts))/n if n else None
            tv = sum(abs(c/n-w/total) for c,w in zip(counts,self.weights))/2 if n else None
            status = "insufficient_data" if n < self.minimum else (
                "alert" if tv >= self.threshold else "below_threshold")
            results[method] = dict(samples=n, status=status, total_variation=tv,
                                   mean_score=mean, reference_mean_score=ref)
        return dict(model_hash=self.version, window_start_unix=(hour-23)*3600,
                    minimum_samples=self.minimum, threshold=self.threshold,
                    write_errors=errors, methods=results)
