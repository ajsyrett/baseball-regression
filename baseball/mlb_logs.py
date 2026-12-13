# Fetch regular-season game results and batting lines from the MLB Stats API.
# Use game_pk for a specific matchup and Game for a team's season sequence.
from functools import lru_cache

import pandas as pd
import requests

API_URL = "https://statsapi.mlb.com/api/v1"

# Map the historical workbook abbreviations to MLB franchise IDs. Florida and Miami share ID 146.
TEAM_IDS = {
    "ARI": 109, "ATL": 144, "BAL": 110, "BOS": 111, "CHC": 112,
    "CHW": 145, "CIN": 113, "CLE": 114, "COL": 115, "DET": 116,
    "HOU": 117, "KCR": 118, "LAA": 108, "LAD": 119, "MIA": 146,
    "MIL": 158, "MIN": 142, "NYM": 121, "NYY": 147, "OAK": 133,
    "PHI": 143, "PIT": 134, "SDP": 135, "SEA": 136, "SFG": 137,
    "STL": 138, "TBR": 139, "TEX": 140, "TOR": 141, "WSN": 120,
}

# Translate MLB response fields to the short names used in batting.py.
BATTING_FIELDS = {
    "PA": "plateAppearances", "AB": "atBats", "R": "runs", "H": "hits",
    "2B": "doubles", "3B": "triples", "HR": "homeRuns", "RBI": "rbi",
    "BB": "baseOnBalls", "IBB": "intentionalWalks", "SO": "strikeOuts",
    "HBP": "hitByPitch", "SF": "sacFlies",
}
COEFFICIENT_COLUMNS = ["coefficient_variation_scored", "coefficient_variation_allowed"]

def get_json(endpoint, **params):
    """Fetch one API response and raise on HTTP errors before parsing JSON."""
    response = requests.get(f"{API_URL}/{endpoint}", params=params, timeout=60)
    response.raise_for_status()
    return response.json()

# All teams in a season share one schedule. Reuse it while processing the team loop.
@lru_cache(maxsize=2)
def completed_schedule(year):
    """Return scored regular-season games in chronological order."""
    payload = get_json(
        "schedule", sportId=1, season=year, gameType="R",
        fields="dates,games,gamePk,officialDate,gameDate,gameNumber,status,"
               "abstractGameState,teams,home,away,team,id,score",
    )

    # Keep scored finals once per game ID. Sorting below separates same-day games.
    games = {
        game["gamePk"]: game
        for day in payload["dates"]
        for game in day["games"]
        if game["status"]["abstractGameState"] == "Final"
        and all("score" in game["teams"][side] for side in ("home", "away"))
    }
    if not games:
        raise ValueError(f"MLB returned no completed regular-season games for {year}")
    return sorted(
        games.values(), key=lambda game: (game["officialDate"], game["gameNumber"], game["gameDate"])
    )

def team_game_results(year, team):
    """Return completed regular-season games in schedule order."""
    team_id = TEAM_IDS["MIA" if team == "FLA" else team]
    team_codes = {value: key for key, value in TEAM_IDS.items()}
    if year < 2012:
        team_codes[146] = "FLA"

    rows = []
    for game in completed_schedule(year):
        home = game["teams"]["home"]
        away = game["teams"]["away"]
        home_id, away_id = home["team"]["id"], away["team"]["id"]
        if team_id not in (home_id, away_id):
            continue
        rows.append({
            "game_pk": game["gamePk"],
            "Game": len(rows) + 1,
            "Date": game["officialDate"],
            "Home": team_id == home_id,
            "Home_Team": team_codes[home_id],
            "Away_Team": team_codes[away_id],
            "Home Score": home["score"],
            "Away Score": away["score"],
        })
    if not rows:
        raise ValueError(f"MLB returned no completed games for {team} in {year}")
    return pd.DataFrame(rows).assign(Date=lambda frame: pd.to_datetime(frame["Date"]))

def team_batting_logs(year, team):
    """Join a team's batting counts to completed games by MLB game ID."""
    games = team_game_results(year, team)
    team_id = TEAM_IDS["MIA" if team == "FLA" else team]
    payload = get_json(
        f"teams/{team_id}/stats", stats="gameLog", group="hitting",
        season=year, sportIds=1, gameType="R", limit=300,
    )
    splits = {
        split["game"]["gamePk"]: split["stat"]
        for group in payload["stats"]
        for split in group["splits"]
    }

    # A missing line would silently change every subsequent rolling window. Fail before aggregation.
    missing = set(games["game_pk"]).difference(splits)
    if missing:
        raise ValueError(f"MLB returned no batting statistics for {team} ({year}), games {sorted(missing)}")

    stats = pd.DataFrame([
        {column: splits[game_id][field] for column, field in BATTING_FIELDS.items()}
        for game_id in games["game_pk"]
    ])
    games["Target"] = (games["Home Score"] > games["Away Score"]).astype(int)
    return pd.concat([games.drop(columns="Home"), stats], axis=1)

def attach_run_variability(pitching, batting, coefficients):
    """Join by MLB game ID, with season game numbers for legacy coefficient files."""

    # Older coefficient pickles have only the season game number. Attach those to pitching
    # first, then use the MLB ID for the batting join so a missing game cannot shift the lineup.
    join_key = "game_pk" if "game_pk" in coefficients.columns else "Game"
    return (
        pitching.merge(coefficients[[join_key, *COEFFICIENT_COLUMNS]], on=join_key, validate="one_to_one")
        .drop(columns="Game")
        .merge(batting.drop(columns="Game"), on="game_pk", validate="one_to_one")
    )
