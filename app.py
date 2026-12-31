import math
import numpy as np
import requests
import streamlit as st
import core
import paste

st.set_page_config(page_title="NextOver", page_icon="🏏")

@st.cache_resource(ttl=7 * 86400, show_spinner="Training on ball-by-ball history (first load takes a few minutes)…")
def load():
    return core.train(core.download())

@st.cache_data(ttl=120, show_spinner=False)  # shared by all visitors: saves free quota
def live(key):
    r = requests.get("https://api.cricapi.com/v1/currentMatches",
                     params={"apikey": key, "offset": 0}, timeout=15)
    r.raise_for_status()
    body = r.json()
    if body.get("status") != "success":
        raise RuntimeError(body.get("reason", "API error or daily limit reached"))
    return [m for m in body.get("data", [])
            if m.get("matchType") == "t20" and m.get("matchStarted")
            and not m.get("matchEnded") and m.get("score")
            and "women" not in m.get("name", "").lower()]

def secret(name):
    try:
        return st.secrets.get(name)
    except Exception:
        return None

st.title("🏏 NextOver")
st.caption("Predicts runs and wicket risk in the next over of a men's T20.")
try:
    models, par, metrics = load()
except Exception as e:
    st.error(f"Could not load match history: {e}")
    st.stop()

def show(innings, done, runs, wkts, target, venue, r1=None, w1=None, r3=None, w3=None):
    if done >= 20 or wkts >= 10 or (target and runs >= target):
        st.info("Innings over.")
        return
    nan = lambda v: np.nan if v is None else v
    p = core.predict(models, core.state(innings, done, runs, wkts, nan(r1), nan(w1),
                     nan(r3), nan(w3), target, par.get(venue, done)))
    st.subheader(f"Over {done + 1}")
    a, b, c = st.columns(3)
    a.metric("Expected runs", f"{p['runs']:.1f}")
    b.metric("80% range (approx.)", f"{p['lo']:.0f}–{p['hi']:.0f}")
    c.metric("Wicket chance", f"{p['wicket']:.0%}")

tab_paste, tab_live, tab_manual = st.tabs(["Paste", "Live", "Manual"])
with tab_paste:
    with st.form("paste_form"):
        text = st.text_area("Paste the scoreboard text", height=200)
        st.form_submit_button("Predict", type="primary")
    if text.strip():
        d, k = paste.parse(text), str(hash(text))
        st.caption("Check what was read and correct anything wrong.")
        c1, c2, c3 = st.columns(3)
        inn = c1.radio("Innings", [1, 2], index=d["innings"] - 1, key="i" + k, horizontal=True)
        tgt = c2.number_input("Target", 0, 500, d["target"], key="t" + k) if inn == 2 else 0
        venue_p = c3.text_input("Venue (optional)", key="v" + k)
        runs_p = c1.number_input("Runs", 0, 500, d["runs"], key="r" + k)
        wkts_p = c2.number_input("Wickets", 0, 10, min(d["wkts"], 10), key="w" + k)
        total = min(int(d["overs"]) * 6 + round(d["overs"] % 1 * 10), 120)  # in balls
        o1, o2 = c3.columns(2)
        full_p = o1.number_input("Overs", 0, 20, total // 6, key="o" + k)
        ball_p = o2.number_input("Balls", 0, 5, total % 6, key="b" + k)
        overs_p = full_p + ball_p / 10
        done_p = math.ceil(overs_p)
        if done_p >= 20 or wkts_p >= 10 or (tgt and runs_p >= tgt):
            if 19 < overs_p < 20 and wkts_p < 10 and not (tgt and runs_p >= tgt):
                st.info("Final over in progress: there is no next over to predict.")
            else:
                st.info("This innings is over, so there is nothing left to predict.")
        else:
            if overs_p != int(overs_p):
                st.caption("Mid-over: forecasts start from the next full over.")
            left = 20 - done_p
            n = st.slider("Overs to predict", 1, left, min(5, left)) if left > 1 else 1
            R, W = paste.simulate(models, par, venue_p, inn, done_p, runs_p, wkts_p,
                                  tgt or None, d["history"])
            i = min(n, R.shape[1]) - 1
            def band(x):
                lo, mid, hi = np.percentile(x, [10, 50, 90])
                return f"{mid:.0f}", f"80% range {lo:.0f}–{hi:.0f}"
            a, b, c = st.columns(3)
            for col, label, x in ((a, f"Runs in next {n} overs", R[:, i] - runs_p),
                                  (b, f"Wickets in next {n} overs", W[:, i] - wkts_p),
                                  (c, "Final score", R[:, -1])):
                mid, rng_text = band(x)
                col.metric(label, mid)
                col.caption(rng_text)
            fell = W > wkts_p
            first = np.where(fell.any(1), fell.argmax(1), -1)
            odds = [(first == j).mean() for j in range(W.shape[1])]
            st.subheader("Next wicket")
            if max(odds):
                best = int(np.argmax(odds))
                st.write(f"Most likely in over {done_p + best + 1} ({odds[best]:.0%}). "
                         f"No further wicket: {(first < 0).mean():.0%}.")
                st.bar_chart({"Chance": {f"{done_p + j + 1:02d}": p for j, p in enumerate(odds)}})
            if tgt:
                st.metric("Chance of reaching the target", f"{(R[:, -1] >= tgt).mean():.0%}")
            st.caption("Multi-over figures are simulations and have not been tested "
                       "against real matches. Only the next-over model has.")

with tab_live:
    key = secret("CRICAPI_KEY")
    matches = []
    if not key:
        st.info("No live key configured. Use the Manual tab.")
    else:
        st.button("Refresh (new data at most every 2 minutes)")
        try:
            matches = live(key)
            if not matches:
                st.info("No live men's T20 in the feed right now. Try the Manual tab.")
        except Exception as e:
            st.warning(f"Live feed unavailable: {type(e).__name__}. Use the Manual tab.")
    if matches:
        m = st.selectbox("Match", matches, format_func=lambda m: m["name"])
        sc = m["score"][:2]
        cur = sc[-1]
        o = float(cur.get("o", 0))
        runs, wkts = int(cur.get("r", 0)), int(cur.get("w", 0))
        done = math.ceil(o)
        target = int(sc[0]["r"]) + 1 if len(sc) == 2 else None
        st.write(f"**{cur.get('inning', '')}**: {runs}/{wkts} after {o} overs")
        innings = len(sc)
        if innings == 1 and (o >= 20 or wkts >= 10):  # innings break: predict the chase
            innings, o, done, target = 2, 0.0, 0, runs + 1
            runs = wkts = 0
            st.caption(f"Innings break. Chasing {target}.")
        if o != int(o):
            st.caption("Mid-over: this is an early estimate from the current score.")
        # Remember end-of-over scores seen in this session to recover momentum.
        seen = st.session_state.setdefault(f"{m['id']}-{innings}", {0: (0, 0)})
        if o == int(o):
            seen[int(o)] = (runs, wkts)
        def diff(k):
            if o != int(o) or done < 1:
                return None, None
            start = max(done - k, 0)
            if start not in seen:
                return None, None
            return runs - seen[start][0], wkts - seen[start][1]
        if 19 < o < 20 and wkts < 10 and not (target and runs >= target):
            st.info("Final over in progress: there is no next over to predict.")
        else:
            show(innings, done, runs, wkts, target, m.get("venue"), *diff(1), *diff(3))
        st.caption("Scores: CricketData.org. Rain-reduced (DLS) games are not handled.")

with tab_manual:
    innings = st.radio("Innings", [1, 2], horizontal=True)
    venue = st.text_input("Venue (optional)", placeholder="Wankhede Stadium")
    c1, c2, c3 = st.columns(3)
    done = c1.number_input("Completed overs", 0, 19, 6)
    runs = c2.number_input("Runs", 0, 400, 50)
    wkts = c3.number_input("Wickets", 0, 9, 1)
    target = st.number_input("Target", 1, 400, 180) if innings == 2 else None
    r1 = w1 = None
    if done and st.checkbox("I know the last over"):
        r1 = st.number_input("Runs in last over", 0, 36, 8)
        w1 = st.number_input("Wickets in last over", 0, 6, 0)
    show(innings, done, runs, wkts, target, venue, r1, w1)

with st.expander("How accurate is this?"):
    mm, bb = metrics["model"], metrics["baseline"]
    st.write(f"Tested on {metrics['test_rows']:,} overs after {metrics['cut']}. "
             "Lower is better. The baseline is the venue's average for that over.")
    st.table({"Model": mm, "Baseline": bb})
    if mm["rmse"] >= bb["rmse"]:
        st.warning("The model does not currently beat the baseline.")
    st.caption("Single overs are very noisy. Not for betting. History: Cricsheet.org.")
