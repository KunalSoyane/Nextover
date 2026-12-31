"""Read a pasted scoreboard and simulate the rest of a T20 innings."""
import math, re
import numpy as np
import pandas as pd
from core import FEATURES

def parse(text):
    scores = [(int(r), int(w), float(o)) for r, w, o in re.findall(
        r"(\d+)\s*[/-]\s*(\d+)\s*\(\s*(\d+(?:\.\d)?)", text)]
    overs, cur = {}, None
    for line in (l.strip().lower() for l in text.splitlines()):
        head = re.fullmatch(r"over\s+(\d+)", line)
        ball = re.fullmatch(r"(\d*)\s*(wd|nb|lb|b|w)?", line)
        if head:
            cur = int(head.group(1))
            overs[cur] = [0, 0]
        elif cur and line and ball:
            n, kind = ball.groups()
            overs[cur][0] += int(n) if n else int(kind in ("wd", "nb", "lb", "b"))
            overs[cur][1] += int(kind == "w")
        elif line:
            cur = None
    out = dict(innings=1, runs=0, wkts=0, overs=0.0, target=0, history=[])
    if not scores:
        return out
    now = scores[0]
    if len(scores) > 1:
        x, y = scores[:2]
        done = lambda t: t[2] >= 20 or t[1] >= 10
        # an untouched 0/0 is a chase only if the other side has finished batting
        unbatted = [t for t in (x, y) if t == (0, 0, 0.0)]
        other = y if x == (0, 0, 0.0) else x
        if unbatted and not done(other):
            now = other
        else:
            first, now = (x, y) if (done(x), x[2]) >= (done(y), y[2]) else (y, x)
            out.update(innings=2, target=first[0] + 1)
    out.update(runs=now[0], wkts=now[1], overs=now[2])
    for n in range(int(now[2]), 0, -1):  # completed overs, newest backwards
        if n not in overs or len(out["history"]) == 3:
            break
        out["history"].insert(0, tuple(overs[n]))
    return out

def simulate(models, par, venue, innings, done, runs, wkts, target, history,
             sims=2000, seed=0):
    """Returns cumulative runs and wickets after each future over, one row per simulation."""
    rng = np.random.default_rng(seed)
    R, W = np.full(sims, runs), np.full(sims, wkts)
    hist = [(np.full(sims, r), np.full(sims, w)) for r, w in history[-3:]]
    path_r, path_w = [], []
    for over in range(done, 20):
        live = (W < 10) & ((R < target) if target else True)
        if not live.any():
            break
        nan = np.full(sims, np.nan)
        full = len(hist) >= min(3, over) and hist
        need = target - R if target else nan
        X = pd.DataFrame(dict(
            innings=innings, over=over, runs=R, wkts=W,
            crr=R / over if over else nan,
            r1=hist[-1][0] if hist else nan, w1=hist[-1][1] if hist else nan,
            r3=sum(h[0] for h in hist) if full else nan,
            w3=sum(h[1] for h in hist) if full else nan,
            need=need, rrr=need / (20 - over) if target else nan,
            par=par.get(venue, over)), index=range(sims))[FEATURES].astype(float)
        mean = np.clip(models["mean"].predict(X), 0.5, None)
        k = mean ** 2 / np.maximum(20.0 - mean, 1.0)  # spread of about 4.5 runs an over
        r = rng.poisson(rng.gamma(k, mean / k))
        w = (rng.random(sims) < models["wkt"].predict(X)).astype(int)
        if target:
            r = np.minimum(r, np.maximum(target - R, 0) + 5)
        r, w = np.where(live, r, 0), np.where(live, w, 0)
        R, W = R + r, W + w
        hist = (hist + [(r, w)])[-3:]
        path_r.append(R)
        path_w.append(W)
    return np.array(path_r).T, np.array(path_w).T
