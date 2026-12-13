
# Build per-team batting features from MLB game logs. The rate helpers accept a
# row and column names so the same formulas work on season and rolling totals.
def obp(df, h, bb, ibb, hbp, sf, ab):
  """Compute the project's on-base rate using its historical walk convention."""

  numerator = df[h] + df[bb] + df[ibb] + df[hbp]
  denominator = df[ab] + df[bb] + df[ibb] + df[hbp] + df[sf]

  return numerator / denominator

def slg(df, h, doubles, triples, hr, ab):
  """Calculate total bases per at-bat, counting each extra-base hit once."""

  singles = df[h] - df[doubles] - df[triples] - df[hr]
  numerator = singles + (2 * df[doubles]) + (3 * df[triples]) + (4 * df[hr])
  denominator = df[ab]

  return numerator / denominator

def ops(df, obp, slg):
  """Add on-base percentage and slugging percentage."""

  return df[obp] + df[slg]

def woba(df, bb, ibb, h, doubles, triples, hr, ab, hbp, sf):
  """Estimate weighted on-base average using the project's fixed event weights."""

  # Subtract intentional walks to isolate unintentional walks in the weighted formula.
  ubb = df[bb] - df[ibb]
  singles = df[h] - df[doubles] - df[triples] - df[hr]

  numerator = .69*ubb + .72*df[hbp] + .89*singles + 1.27*df[doubles] + 1.62*df[triples] + 2.1*df[hr]
  denominator = df[ab] + ubb + df[hbp] + df[sf]

  return numerator / denominator

from mlb_logs import team_batting_logs

def bat_logs(year, team, rolling_days=10, *, include_game_id=False):
  """Return lagged batting rates and game outcomes. rolling_days counts games."""
  batting_log = team_batting_logs(year, team)

  batting_log['RPG'] = batting_log['R'].expanding().mean()

  columns_to_cumsum = ['PA',	'AB',	'R', 'H',	'2B', '3B',	'HR',
                       'RBI',	'BB',	'IBB',	'SO', 'HBP', 'SF']

  # Compute both windows from raw counts. Dividing totals weights games by opportunities.
  rolling_columns = [x + '_rolling' for x in columns_to_cumsum]

  batting_log[rolling_columns] = batting_log[columns_to_cumsum].rolling(rolling_days).sum()
  batting_log[columns_to_cumsum] = batting_log[columns_to_cumsum].cumsum()

  batting_log['OBP'] = batting_log.apply(obp, args = ['H', 'BB', 'IBB', 'HBP', 'SF', 'AB'], axis = 1)
  batting_log['OBP_rolling'] = batting_log.apply(obp, args = ['H_rolling', 'BB_rolling', 'IBB_rolling', 'HBP_rolling', 'SF_rolling', 'AB_rolling'], axis = 1)
  batting_log['SLG'] = batting_log.apply(slg, args = ['H', '2B', '3B', 'HR', 'AB'], axis = 1)
  batting_log['SLG_rolling'] = batting_log.apply(slg, args = ['H_rolling', '2B_rolling', '3B_rolling', 'HR_rolling', 'AB_rolling'], axis = 1)
  batting_log['OPS'] = batting_log.apply(ops, args = ['OBP', 'SLG'], axis = 1)
  batting_log['OPS_rolling'] = batting_log.apply(ops, args = ['OBP_rolling', 'SLG_rolling'], axis = 1)
  batting_log['WOBA'] = batting_log.apply(woba, args = ['BB', 'IBB', 'H', '2B', '3B', 'HR', 'AB', 'HBP', 'SF'], axis = 1)
  batting_log['WOBA_rolling'] = batting_log.apply(woba, args = ['BB_rolling', 'IBB_rolling', 'H_rolling', '2B_rolling', '3B_rolling', 'HR_rolling', 'AB_rolling', 'HBP_rolling', 'SF_rolling'], axis = 1)

  stats = ['OPS', 'OPS_rolling', 'OBP', 'OBP_rolling', 'SLG', 'SLG_rolling',
           'WOBA', 'WOBA_rolling', 'RPG']

  # Move only the features forward one game. Scores and Target stay on the game being predicted.
  batting_log[stats] = batting_log[stats].shift(1)

  columns = ['Target', 'Game', 'Date', 'Home_Team', 'Away_Team', 'Home Score', 'Away Score']
  if include_game_id:
    columns.append('game_pk')
  batting_log = batting_log[columns + stats].dropna()

  return batting_log
