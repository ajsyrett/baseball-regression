"""Replay the original 2024 FanDuel backtests with corrected starter inputs."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "baseball"))
from pitching import pregame_starter_stats

def main():
    """Rebuild the 2024 starter deltas, then compare both models at closing prices."""

    # The only intended difference between the two prediction runs is the 2024 starter data.
    data = ROOT / "pybaseball data"
    season = data / "2024"
    starts = pd.read_pickle(season / "starting_pitchers.pkl")
    snapshots = pd.read_pickle(season / "daily_pitching_ranges.pkl")

    # Each game has two starters. Include the team in the key to keep the two sides separate.
    rates = pd.concat([
        pregame_starter_stats(games, snapshots).assign(team=team)
        for team, games in starts.items()
    ]).set_index(["game_pk", "team"], verify_integrity=True)
    games = pd.read_excel(season / "2024_test_data.xlsx", parse_dates=["Date"])
    corrected = games.copy()

    # Align both teams to workbook order before subtracting away rates from home rates.
    # A missing lookup stays visible as NaN so the check below catches it.
    for field in rates.columns:
        sides = [
            rates[field].reindex(pd.MultiIndex.from_arrays([games.game_pk, games[col]])).to_numpy()
            for col in ["Home_Team", "Away_Team"]
        ]
        corrected[field + "_delta"] = sides[0] - sides[1]
    rates_updated = [field + "_delta" for field in rates.columns]
    assert corrected[rates_updated].notna().all().all()
    corrected.to_csv(season / "2024_test_data_corrected.csv", index=False)

    # Reuse the local notebook's first code cell for the May cutoff and feature order.
    # It prepares model_data before the notebook's own train/test split.
    notebook = json.loads((ROOT / "notebooks/model_experiments.ipynb").read_text())
    setup = next("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    namespace = {}
    exec(compile(setup, "model_experiments.ipynb", "exec"), namespace)
    train, features = namespace["model_data"], namespace["feature_names"]
    assert train.Date.dt.year.max() == 2023

    # Refit on all available pre-2024 games. Both versions use the same trained models.
    scaler = StandardScaler().fit(train[features])
    x = scaler.transform(train[features])
    logistic = LogisticRegression().fit(x, train.Target)
    neural = MLPClassifier(hidden_layer_sizes=(32,16), activation="relu", solver="adam",
                           batch_size=256, alpha=0.01, random_state=42)

    # The original neural backtest selected 12 passes using 2023 validation loss.
    for _ in range(12):
        neural.partial_fit(x, train.Target, classes=[0,1])

    # Normalize sportsbook abbreviations to match the workbook. Multiple games for
    # the same pair on the same date cannot be matched reliably by this key.
    odds = pd.read_csv(data / "odds_flat.csv")
    odds = odds[odds.date.str.startswith("2024") & odds.market.eq("moneyline")
                & odds.sportsbook.eq("fanduel")].copy()
    aliases = dict(ATH="OAK", AZ="ARI", KC="KCR", SD="SDP", SF="SFG", TB="TBR", WAS="WSN", CWS="CHW")
    odds = odds.assign(Date=pd.to_datetime(odds.date), Home_Team=odds.home.replace(aliases),
                       Away_Team=odds.away.replace(aliases))
    keys = ["Date", "Home_Team", "Away_Team"]
    odds = odds[~odds.duplicated(keys, False)]
    ledgers = []
    for version, frame in [("original", games), ("corrected", corrected)]:
        frame = frame.rename(columns={"era_starter_delta":"ERA_starter_delta",
                                      "whip_starter_delta":"WHIP_starter_delta"})
        frame = frame[frame.Date.dt.month.ge(5)].dropna(subset=features)
        m = frame[~frame.duplicated(keys, False)].merge(odds, on=keys, validate="one_to_one")

        # Use scores to verify the matched game. Only the named features enter the models.
        m = m[(m.home_score == m["Home Score"]) & (m.away_score == m["Away Score"])
              & (m.home_score != m.away_score) & m.closing_home_odds.abs().ge(100)
              & m.closing_away_odds.abs().ge(100)]
        assert len(m) == 1815 and m.game_pk.is_unique

        # Require exactly the same games in the same order for the paired comparison.
        if version == "original":
            original_ids = m.game_pk.to_numpy()
        else:
            np.testing.assert_array_equal(original_ids, m.game_pk)

        # Convert American prices to total payouts, including the original one-unit stake.
        def decimal(a):
            """Return the total payout for a winning one-unit bet."""
            return 1 + np.where(a > 0, a / 100, 100 / a.abs())
        dh, da = decimal(m.closing_home_odds), decimal(m.closing_away_odds)
        for name, model, previous in [
            ("logistic", logistic, "fanduel_backtest_bets.csv"),
            ("neural", neural, "neural_fanduel_backtest_bets.csv"),
        ]:
            p = model.predict_proba(scaler.transform(m[features]))[:,1]

            # Compare expected net returns at the closing prices. Pick the better side
            # only when its estimated profit exceeds zero.
            eh, ea = p * dh - 1, (1-p) * da - 1
            home, bet = eh >= ea, np.maximum(eh, ea) > 0
            win = home == (m.home_score > m.away_score)

            # Record net profit, excluding returned stake. The ledger below keeps only bets.
            pnl = np.where(win, np.where(home, dh, da)-1, -1)
            ledger = m[["Date","game_pk","Home_Team","Away_Team","closing_home_odds","closing_away_odds"]].assign(
                model=name, version=version, p_home=p, pick=np.where(home,m.Home_Team,m.Away_Team),
                net_units=pnl).loc[bet]
            if version == "original":
                # Reproduce the earlier bets and payouts before attributing any change to the fix.
                old = pd.read_csv(season / previous).set_index("game_pk")
                assert set(old.index) == set(ledger.game_pk)
                np.testing.assert_allclose(ledger.net_units, old.loc[ledger.game_pk,"net_units"])
            ledgers.append(ledger)
            print(version,name,len(ledger),win[bet].sum(),ledger.net_units.sum(),ledger.net_units.mean(),flush=True)
    pd.concat(ledgers).to_csv(season / "starter_correction_backtest.csv", index=False)

if __name__ == "__main__":
    main()
