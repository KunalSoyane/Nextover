"""Pipeline tests on synthetic Cricsheet-shaped data (no network)."""
import random
import core

def fake(n=300):
    out = []
    for i in range(n):
        inns = []
        for no in (1, 2):
            overs = [{"over": o, "deliveries": [
                {"runs": {"total": random.choice([0, 1, 1, 2, 4, 6])},
                 **({"wickets": [{"kind": "bowled"}]} if random.random() < .04 else {})}
                for _ in range(6)]} for o in range(20)]
            inns.append({"overs": overs, **({"target": {"runs": 170, "overs": 20}} if no == 2 else {})})
        out.append({"info": {"overs": 20, "gender": "male", "venue": "X, Y",
                             "dates": [f"{2024 + i * 3 // n}-{i % 12 + 1:02d}-01"]}, "innings": inns})
    return out

def test_state_includes_last_over():
    df, _ = core.build(fake(1))
    a, b = df.iloc[0], df.iloc[1]
    assert b.runs == a.y and b.r1 == a.y

def test_train_predict():
    random.seed(0)
    models, par, m = core.train(fake())
    p = core.predict(models, core.state(1, 6, 50, 1, 8, 0, 24, 1, None, par.get("X", 6)))
    assert p["lo"] <= p["runs"] <= p["hi"] and 0 <= p["wicket"] <= 1
    assert m["test_rows"] > 0

def test_slim_changes_nothing():
    random.seed(1)
    data = fake(5)
    assert core.build(data)[0].equals(core.build([core.slim(m) for m in data])[0])
