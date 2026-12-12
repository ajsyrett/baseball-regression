
def obp(df, h, bb, ibb, hbp, sf, ab):

  numerator = df[h] + df[bb] + df[ibb] + df[hbp]
  denominator = df[ab] + df[bb] + df[ibb] + df[hbp] + df[sf]

  return numerator / denominator

def slg(df, h, doubles, triples, hr, ab):

  singles = df[h] - df[doubles] - df[triples] - df[hr]
  numerator = singles + (2 * df[doubles]) + (3 * df[triples]) + (4 * df[hr])
  denominator = df[ab]

  return numerator / denominator

def ops(df, obp, slg):

  return df[obp] + df[slg]

def woba(df, bb, ibb, h, doubles, triples, hr, ab, hbp, sf):
  ubb = df[bb] - df[ibb]
  singles = df[h] - df[doubles] - df[triples] - df[hr]

  numerator = .69*ubb + .72*df[hbp] + .89*singles + 1.27*df[doubles] + 1.62*df[triples] + 2.1*df[hr]
  denominator = df[ab] + ubb + df[hbp] + df[sf]

  return numerator / denominator

################################################################################
################################################################################

from pybaseball import team_game_logs
import pandas as pd
import numpy as np

def bat_logs(year, team, rolling_days = 10):

  batting_log = team_game_logs(year, team)

  string_dates = batting_log['Date']\
    .str.replace(' (1)', '')\
    .str.replace(' (2)', '')\
    .str.replace(' (3)', '')\
    .str.replace('susp', '')\
    .map(lambda x: x + f' {year}')

  batting_log['Date'] = pd.to_datetime(string_dates, format='%b %d %Y')

  batting_log['Home_Team'] = batting_log.apply(lambda x: team if x['Home'] == True else x['Opp'], axis=1)

  batting_log['Away_Team'] = batting_log.apply(lambda x: x['Opp'] if x['Home'] == True else team, axis=1)

  batting_log['Rslt'] = batting_log['Rslt']\
                .str.split(',')\
                .map(lambda x: x[1])\
                .str.split('-')

  batting_log['Home Score'] = batting_log.apply(lambda x: int(x['Rslt'][0]) if x['Home'] == True else int(x['Rslt'][1]), axis = 1)
  batting_log['Away Score'] = batting_log.apply(lambda x: int(x['Rslt'][1]) if x['Home'] == True else int(x['Rslt'][0]), axis = 1)
  batting_log['Target'] = batting_log.apply(lambda x: 1 if x['Home Score'] > x['Away Score'] else 0, axis = 1)

  batting_log = batting_log.drop(['Home','Opp','Rslt'], axis=1)

  batting_log['RPG'] = batting_log['R'].expanding().mean()

  columns_to_cumsum = ['PA',	'AB',	'R', 'H',	'2B', '3B',	'HR',
                       'RBI',	'BB',	'IBB',	'SO', 'HBP', 'SF']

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

  batting_log[stats] = batting_log[stats].shift(1)

  batting_log = batting_log[['Target', 'Game', 'Date', 'Home_Team', 'Away_Team',
                             'Home Score', 'Away Score'] + stats].dropna()

  return batting_log
