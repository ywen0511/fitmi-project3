"""Mechanical check of paired planner scores. Run separately per restored fit."""
import hashlib
import json
import math
import sys
from pathlib import Path

def require(ok, message):
    if not ok:
        raise SystemExit("REJECT: " + message)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def digest(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)

def verify(expected, rows, checkpoint):
    require(isinstance(expected, list) and len(expected) >= 2, "missing locked probes")
    require(all(map(digest, expected)) and len(set(expected)) == len(expected), "invalid probe IDs")
    require(digest(checkpoint), "invalid checkpoint")
    seen = set()
    effects = []
    for row in rows:
        key = row["probe"]
        require(key in expected and key not in seen, "unexpected or duplicate probe")
        seen.add(key)
        require(row["checkpoint"] == checkpoint, "wrong fitted model")
        def scores(name):
            v = row[name]
            require(isinstance(v, list) and len(v) == 64, "expected 64 first-round plans")
            require(all(type(x) in (int, float) and math.isfinite(x) for x in v), "invalid score")
            return v
        low, high = scores("low"), scores("high")
        def distance(a, b):
            return max(abs(x-y) for x, y in zip(a, b))
        noise = max(distance(low, scores("replay_low")), distance(high, scores("replay_high")))
        tol = 1e-7 + 1e-6 * max(1., max(map(abs, low + high)))
        require(noise <= tol, "non-reproducible scores")
        require(distance(scores("frozen_low"), scores("frozen_high")) <= tol, "frozen control changed")
        for name, ref in (("private_low", low), ("private_high", high)):
            require(distance(ref, scores(name)) <= tol, "private or future inputs changed scores")
        delta = [x-y for x, y in zip(high, low)]
        span = max(delta) - min(delta)
        require(math.isfinite(span), "overflow")
        effects.append((span, span > 10 * tol))
    require(seen == set(expected), "incomplete probe coverage")
    hits = sum(flag for _, flag in effects)
    print(json.dumps({"probes": len(seen), "responsive": hits, "max_span": max(v for v, _ in effects)}))
    require(hits > 0, "no detectable change in relative plan values")

if __name__ == "__main__":
    _, manifest, trace, model = sys.argv
    with open(trace, encoding="utf8") as f:
        verify(json.loads(Path(manifest).read_text()), (json.loads(line) for line in f), sha(model))
