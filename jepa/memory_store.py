"""Durable, label-free histories and a transactional journal of revisit decisions."""
import json
import math
from numbers import Integral, Real
import sqlite3

from .active_policy import CHANGE, STATIC, THRESHOLD


FIELDS = frozenset((*STATIC, *CHANGE, 'views', 'harmonic', 'frequency'))


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError('Expected a finite numerical measurement')
    return int(value) if isinstance(value, Integral) else float(value)


def _record(obs):
    if not {'strength', 'proposed'} <= obs.keys() <= FIELDS:
        raise ValueError('Expected spectral diagnostics without extra metadata')
    record = {key: _number(value) for key, value in obs.items()}
    if not isinstance(record['proposed'], int) or record['proposed'] < 1:
        raise ValueError('Expected a positive integer proposal')
    return record


def _identity(item, fields):
    if item.keys() != fields or not isinstance(item['id'], str) or not item['id']:
        raise ValueError('Expected an opaque id and the specified fields only')
    return item['id']


class Memory:
    """Open with a context manager. A failed seed or round leaves no partial writes."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.db = sqlite3.connect(self.path)
        try:
            self.db.executescript("""
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS items(
                    id TEXT PRIMARY KEY, a TEXT NOT NULL, b TEXT NOT NULL, decision INTEGER
                );
                CREATE TABLE IF NOT EXISTS rounds(
                    turn INTEGER PRIMARY KEY, sensor TEXT
                );
                CREATE TABLE IF NOT EXISTS attempts(
                    turn INTEGER REFERENCES rounds(turn), position INTEGER,
                    id TEXT REFERENCES items(id), observation TEXT NOT NULL,
                    score REAL NOT NULL, decision INTEGER,
                    PRIMARY KEY(turn, position), UNIQUE(turn, id)
                );
            """)
        except Exception:
            self.db.close()
            raise
        return self

    def __exit__(self, *exc):
        self.db.close()

    def seed(self, items):
        """Round zero marks a completed initialization, even for an empty queue."""
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if self.db.execute('SELECT 1 FROM rounds LIMIT 1').fetchone():
                raise ValueError('Memory already initialized')
            self.db.execute('INSERT INTO rounds VALUES (0, NULL)')
            seen = set()
            for item in items:
                key = _identity(item, {'id', 'a', 'b'})
                if key in seen:
                    raise ValueError('Duplicate id')
                seen.add(key)
                a, b = ([_record(h) for h in item[s]] for s in ('a', 'b'))
                if any(h['strength'] >= THRESHOLD for h in a + b):
                    raise ValueError('Only unresolved observations belong in memory')
                self.db.execute('INSERT INTO items VALUES (?, ?, ?, NULL)',
                                (key, json.dumps(a), json.dumps(b)))

    def pending(self):
        rows = self.db.execute('SELECT id, a, b FROM items WHERE decision IS NULL ORDER BY id')
        return [dict(id=k, a=json.loads(a), b=json.loads(b)) for k, a, b in rows]

    def last_round(self):
        return self.db.execute('SELECT COALESCE(MAX(turn), 0) FROM rounds').fetchone()[0]

    def apply(self, round_number, sensor, attempts):
        """Commit the next round, preserving input order and advancing on empty rounds."""
        if sensor not in ('a', 'b'):
            raise ValueError('Unknown sensor')
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            last = self.db.execute('SELECT MAX(turn) FROM rounds').fetchone()[0]
            if last is None or type(round_number) is not int or round_number != last+1:
                raise ValueError('Seed memory first and apply consecutive rounds')
            self.db.execute('INSERT INTO rounds VALUES (?, ?)', (round_number, sensor))
            seen = set()
            for i, attempt in enumerate(attempts):
                key = _identity(attempt, {'id', 'observation', 'score'})
                if key in seen:
                    raise ValueError('Duplicate attempt in one round')
                seen.add(key)
                score = _number(attempt['score'])
                obs = _record(attempt['observation'])
                decision = obs['proposed'] if obs['strength'] >= THRESHOLD else None
                row = self.db.execute('SELECT a, b FROM items WHERE id=? AND decision IS NULL',
                                      (key,)).fetchone()
                if row is None:
                    raise ValueError('Item missing or already resolved')
                histories = list(row)
                idx = int(sensor == 'b')
                histories[idx] = json.dumps(json.loads(row[idx]) + [obs])
                self.db.execute('UPDATE items SET a=?, b=?, decision=? WHERE id=?',
                                (*histories, decision, key))
                self.db.execute('INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?)',
                                (round_number, i, key, json.dumps(obs), score, decision))

    def log(self):
        rows = self.db.execute("""
            SELECT turn, sensor, id, observation, score, decision
            FROM attempts JOIN rounds USING(turn) ORDER BY turn, position
        """)
        return [dict(round=t, sensor=s, id=k, observation=json.loads(obs), score=score,
                     decision=decision) for t, s, k, obs, score, decision in rows]
