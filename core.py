"""Data, features and models for next-over prediction (men's T20)."""
import io, json, time, zipfile
from collections import defaultdict
import numpy as np
import pandas as pd
import requests
import lightgbm as lgb

URLS = ["https://cricsheet.org/downloads/t20s_male_json.zip",
        "https://cricsheet.org/downloads/ipl_male_json.zip"]
FEATURES = ["innings", "over", "runs", "wkts", "crr", "r1", "w1", "r3", "w3",
            "need", "rrr", "par"]
NOT_WICKETS = {"retired hurt", "retired not out"}

def log(msg):
    print(f"[nextover {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def venue_key(v):
    return (v or "").split(",")[0].strip().lower()

def state(innings, over, runs, wkts, r1, w1, r3, w3, target, par):
    """One feature row. `over` = completed overs. Used by training AND live."""
    need = target - runs if target else np.nan
    return dict(innings=innings, over=over, runs=runs, wkts=wkts,
                crr=runs / over if over else np.nan, r1=r1, w1=w1, r3=r3, w3=w3,
                need=need, rrr=need / (20 - over) if target else np.nan, par=par)

def slim(m):
    """Collapse each over to one record so free hosting does not run out of memory."""
    keep = ("overs", "gender", "venue", "dates")
    inns = []
    for i in m.get("innings", []):
        overs = [{"over": o["over"], "deliveries": [{
            "runs": {"total": sum(d["runs"]["total"] for d in o["deliveries"])},
            "wickets": [{"kind": x.get("kind")} for d in o["deliveries"]
                        for x in d.get("wickets", [])]}]} for o in i.get("overs", [])]
        inns.append({"overs": overs, "target": i.get("target", {}),
                     "super_over": i.get("super_over", False)})
    return {"info": {k: m["info"].get(k) for k in keep}, "innings": inns}

def download():
    matches = []
    for url in URLS:
        log(f"downloading {url}")
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            matches += [slim(json.loads(z.read(n))) for n in z.namelist() if n.endswith(".json")]
        log(f"parsed {len(matches)} matches")
    return matches

class Par:
    """Average runs per over number at a venue, shrunk towards the global average."""
    def __init__(self):
        self.g = defaultdict(lambda: [0, 0])
        self.v = defaultdict(lambda: [0, 0])
    def get(self, venue, over):
        gs, gn = self.g[over]
        glob = gs / gn if gn else 8.0
        s, n = self.v[(venue_key(venue), over)]
        return (s + 20 * glob) / (n + 20)
    def add(self, venue, over, runs):
        for d, k in ((self.g, over), (self.v, (venue_key(venue), over))):
            d[k][0] += runs
            d[k][1] += 1

def build(matches):
    rows, par = [], Par()
    for m in sorted(matches, key=lambda m: m["info"]["dates"][0]):
        info = m["info"]
        if info.get("overs") != 20 or info.get("gender") != "male":
            continue
        seen = []
        innings = [i for i in m.get("innings", []) if not i.get("super_over")]
        for no, inn in enumerate(innings[:2], 1):
            tgt = inn.get("target", {})
            if tgt and float(tgt.get("overs", 20)) != 20:
                continue  # rain-reduced chase
            runs = wkts = 0
            hist = []
            for o in inn.get("overs", []):
                n = int(o["over"])
                ds = o["deliveries"]
                r = sum(d["runs"]["total"] for d in ds)
                w = sum(1 for d in ds for x in d.get("wickets", [])
                        if x.get("kind") not in NOT_WICKETS)
                last = hist[-3:]
                row = state(no, n, runs, wkts,
                            last[-1][0] if last else np.nan,
                            last[-1][1] if last else np.nan,
                            sum(a for a, _ in last) if last else np.nan,
                            sum(b for _, b in last) if last else np.nan,
                            tgt.get("runs"), par.get(info.get("venue"), n))
                row.update(y=r, y_w=int(w > 0), date=info["dates"][0])
                rows.append(row)
                seen.append((n, r))
                hist.append((r, w))
                runs += r
                wkts += w
        for n, r in seen:  # update only after the match: no leakage
            par.add(info.get("venue"), n, r)
    return pd.DataFrame(rows), par

def _fit(X, y, **kw):
    p = dict(learning_rate=0.02, num_leaves=15, min_child_samples=200,
             subsample=0.8, subsample_freq=1, verbosity=-1, seed=42, num_threads=1, **kw)
    return lgb.train(p, lgb.Dataset(X, y), num_boost_round=400)

def mask_momentum(df, frac=0.3):
    """Live feeds often lack recent overs, so teach the model to cope without them."""
    df = df.copy()
    idx = df.sample(frac=frac, random_state=1).index
    df.loc[idx, ["r1", "w1", "r3", "w3"]] = np.nan
    return df

def _models(df):
    X = mask_momentum(df)[FEATURES]
    log(f"training 4 models on {len(df)} overs")
    return dict(mean=_fit(X, df.y, objective="poisson"),
                lo=_fit(X, df.y, objective="quantile", alpha=0.1),
                hi=_fit(X, df.y, objective="quantile", alpha=0.9),
                wkt=_fit(X, df.y_w, objective="binary"))

def train(matches):
    log("building features")
    df, par = build(matches)
    log("testing against baseline")
    cut = str((pd.to_datetime(df.date.max()) - pd.DateOffset(months=12)).date())
    tr, te = df[df.date <= cut], df[df.date > cut]
    pred = _fit(mask_momentum(tr)[FEATURES], tr.y, objective="poisson").predict(te[FEATURES])
    def score(p):
        e = te.y - p
        return dict(mae=float(e.abs().mean()), rmse=float(np.sqrt((e ** 2).mean())))
    metrics = dict(rows=len(df), test_rows=len(te), cut=cut,
                   model=score(pred), baseline=score(te.par))
    models = _models(df)
    log("ready")
    return models, par, metrics

def predict(models, row):
    X = pd.DataFrame([row])[FEATURES].astype(float)
    mean, lo, hi, wkt = (float(models[k].predict(X)[0]) for k in ("mean", "lo", "hi", "wkt"))
    return dict(runs=mean, lo=max(0.0, min(lo, mean)), hi=max(hi, mean), wicket=wkt)
