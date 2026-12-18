"""Single-node queue. Retain text only while an operator needs to review it."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon


class Queue:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS tickets(
                id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP,
                message TEXT, intent TEXT, confidence REAL, reason TEXT, status TEXT,
                resolution TEXT, resolved TEXT, latency REAL, version TEXT, candidates TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS backlog ON tickets(status, id)")

    def insert(self, message, result, ms, version):
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(
                """INSERT INTO tickets
                (message,intent,confidence,reason,status,latency,version,candidates)
                VALUES (?,?,?,?,?,?,?,?)""",
                (
                    message if result["status"] == "pending" else None,
                    result["intent"],
                    result["confidence"],
                    result["reason"],
                    result["status"],
                    ms,
                    version,
                    json.dumps(result["alternatives"]),
                ),
            ).lastrowid

    def resolve(self, ticket, intent):
        with closing(sqlite3.connect(self.path)) as db, db:
            return (
                db.execute(
                    """UPDATE tickets SET resolution=?, resolved=CURRENT_TIMESTAMP,
                status='resolved', message=NULL WHERE id=? AND status='pending'""",
                    (intent, ticket),
                ).rowcount
                == 1
            )

    def list(self, status):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            order = "ASC" if status == "pending" else "DESC"
            rows = db.execute(
                f"""SELECT * FROM tickets WHERE status=? ORDER BY id {order}
                                  LIMIT 100""",
                (status,),
            )
            return [dict(row) for row in rows]

    def stats(self, names, reference, version):
        with closing(sqlite3.connect(self.path)) as db:
            totals = dict(
                db.execute("SELECT status,count(*) FROM tickets GROUP BY status")
            )
            rows = db.execute(
                """SELECT intent,reason,latency FROM tickets
                WHERE version=? ORDER BY id DESC LIMIT 200""",
                (version,),
            ).fetchall()
        result = dict(
            counts=totals,
            window=len(rows),
            drift=None,
            limit=None,
            p95=None,
            escalations=0,
            flagged=False,
            top=[],
        )
        if rows:
            counts = np.bincount(
                [names.index(r[0]) for r in rows], minlength=len(names)
            )
            result.update(
                p95=float(np.percentile([r[2] for r in rows], 95)),
                escalations=sum(r[1] != "accepted" for r in rows),
                top=[
                    (names[i], int(counts[i]))
                    for i in counts.argsort()[::-1][:5]
                    if counts[i]
                ],
            )
            if len(rows) >= 50:
                ref = np.array(reference) / sum(reference)
                draws = np.random.default_rng(42).multinomial(len(rows), ref, 1000)
                limit = float(
                    np.quantile(
                        jensenshannon(draws, ref[None, :], axis=1, base=2), 0.99
                    )
                )
                distance = float(jensenshannon(counts, ref, base=2))
                result.update(drift=distance, limit=limit, flagged=distance > limit)
        return result
