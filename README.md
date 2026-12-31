# NextOver
Next-over runs, range and wicket risk for men's T20. LightGBM + Streamlit.

## Go live (free, about 10 minutes)
1. Create a free key at https://cricketdata.org (100 requests a day, no card).
2. Create a public GitHub repo `nextover` and upload every file in this folder.
3. At https://share.streamlit.io choose "Create app", pick the repo, main file `app.py`.
4. In Advanced settings > Secrets, add: `CRICAPI_KEY = "your-key"` (never commit it).
5. Deploy. The first load downloads Cricsheet data and trains the model.
6. Open "How accurate is this?" and check the model beats the baseline.

Run locally: `pip install -r requirements.txt && streamlit run app.py`

## Limits
- Men's T20 only, trained on T20 internationals and the IPL.
- Live scores are near-live; 100 requests a day is shared by all visitors.
- Momentum is only known for overs seen during your session.
- No batter or bowler features. No DLS handling. Not for betting.

Data: [Cricsheet](https://cricsheet.org). Live scores: CricketData.org.
