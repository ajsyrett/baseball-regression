from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parent / "pybaseball data"
starter = ["fip_starter", "era_starter", "whip_starter"]
bullpen = [f"{rate}_bullpen{window}" for rate in ["fip", "era", "whip"] for window in ["", "_rolling"]]
batting = [f"{rate}{window}" for rate in ["OPS", "OBP", "SLG", "WOBA"] for window in ["", "_rolling"]] + ["RPG"]
groups = {"Market": [], "Starters": starter, "Bullpen": bullpen, "Batting": batting, "Combined": starter + bullpen + batting}
history = pd.read_excel(root / "all_games.xlsx", parse_dates=["Date"])
history = history[history.Date.dt.year.between(2021, 2023)].copy()
for feature in groups["Combined"]:
    original = {"era_starter":"ERA_starter", "whip_starter":"WHIP_starter"}.get(feature, feature)
    history[feature+"_delta"] = history[original+"_home"] - history[original+"_away"]
current = pd.read_csv(root / "2024/2024_test_data_corrected.csv", parse_dates=["Date"])
features = [f+"_delta" for f in groups["Combined"]]
keys = ["Date", "Home_Team", "Away_Team"]
cols = keys + ["game_pk", "Target", "Home Score", "Away Score"] + features
games = pd.concat([history[cols], current[cols]]).dropna()
games = games.loc[games.Date.dt.month.ge(5)]
odds = pd.read_csv(root / "odds_flat.csv").query("market == 'moneyline' and sportsbook == 'fanduel'").copy()
codes = dict(ATH="OAK", AZ="ARI", KC="KCR", SD="SDP", SF="SFG", TB="TBR", WAS="WSN", CWS="CHW")
odds = odds.assign(Date=pd.to_datetime(odds.date), Home_Team=odds.home.replace(codes), Away_Team=odds.away.replace(codes))
g = games[~games.duplicated(keys,False)].merge(odds[~odds.duplicated(keys,False)], on=keys, validate="one_to_one")
g = g[(g.home_score == g["Home Score"]) & (g.away_score == g["Away Score"]) & (g.home_score != g.away_score)].copy()
for side in ["home","away"]:
    price = g["opening_"+side+"_odds"]
    g["decimal_"+side] = np.where(price.abs() >= 100, 1+np.where(price>0,price/100,-100/price), np.nan)
g = g.dropna(subset=["decimal_home","decimal_away"])
assert g.game_pk.is_unique and g.Target.eq(g.home_score > g.away_score).all()
g["market"] = g.decimal_away / (g.decimal_home + g.decimal_away)
rows = []
for year in [2022,2023,2024]:
    train = g[g.Date.dt.year < year]
    test = g[g.Date.dt.year == year]
    for name, block in groups.items():
        p = test.market.to_numpy()
        if block:
            names = [f+"_delta" for f in block]
            scaler = StandardScaler().fit(train[names])
            x = scaler.transform(train[names])
            offset = logit(train.market.to_numpy())
            y = train.Target.to_numpy()
            def objective(w):
                z = offset + x @ w
                return np.sum(np.logaddexp(0,z)-y*z) + w@w/2, x.T@(expit(z)-y)+w
            fit = minimize(objective,np.zeros(len(names)),jac=True,method="L-BFGS-B")
            assert fit.success
            p = expit(logit(p) + scaler.transform(test[names]) @ fit.x)
        eh = p*test.decimal_home - 1
        ea = (1-p)*test.decimal_away - 1
        bet = np.maximum(eh,ea)>1e-10
        home = eh >= ea
        won = home.eq(test.Target.astype(bool))
        pnl = np.where(won,np.where(home,test.decimal_home,test.decimal_away)-1,-1)
        rows.append(test[["Date","game_pk","Target","opening_home_odds","opening_away_odds"]].assign(
            model=name,year=year,p_home=p,bet=bet,side=np.where(bet,np.where(home,"home","away"),"pass"),
            net=np.where(bet,pnl,0)))
pred = pd.concat(rows)
pred.to_csv(root / "opening_market_predictions.csv",index=False)
for yr, subset in [("2022-23",pred[pred.year<2024]),("2024",pred[pred.year==2024])]:
    for name,d in subset.groupby("model",sort=False):
        print(yr,name,len(d),round(log_loss(d.Target,d.p_home),5),d.bet.sum(),round(d.net.sum(),2),round(100*d.net.sum()/max(1,d.bet.sum()),2))
print(pred.query("model=='Market'").groupby("year").size())
