# Build pitching inputs for each team game. Bullpen history follows the team,
# while starter history follows the individual pitcher identified for that game.
def change_inning_format(x):
  """Convert baseball notation to innings. For example, 5.2 means five and two thirds."""
  if round(x % 1,1) == 0.1:
    return (x - 0.1) + (1/3)
  if round(x % 1, 1) == 0.2:
    return (x - 0.2) + (2/3)
  return x

def era(df, ip, er):
  """Return earned runs per nine innings."""
  try:
    return (df[er] / df[ip])*9
  except ZeroDivisionError:
    return np.nan

def whip(df, bb, h, ip):
  """Return walks plus hits per inning pitched."""
  try:
    return (df[bb] + df[h]) / df[ip]
  except ZeroDivisionError:
    return np.nan

def fip(df, hr, bb, k, hbp, ip):
  """Compute the project's fielding-independent pitching score without a league constant."""
  try:
    return (13*df[hr] + 3*df[bb] - 2*df[k] + df[hbp]) / df[ip]
  except ZeroDivisionError:
    return np.nan

from pybaseball import team_game_logs

def pitch_logs(year, team):
  """Parse the legacy pybaseball pitching log into home and away score columns."""
  pitching_log = team_game_logs(year, team, log_type = 'pitching')

  string_dates = pitching_log['Date']\
    .str.replace(' (1)', '')\
    .str.replace(' (2)', '')\
    .str.replace(' (3)', '')\
    .str.replace('(1)', '')\
    .str.replace('(2)', '')\
    .str.replace('(3)', '')\
    .str.replace('susp', '')\
    .map(lambda x: x + f' {year}')

  pitching_log['Date'] = pd.to_datetime(string_dates, format='%b %d %Y')

  pitching_log['Home_Team'] = pitching_log.apply(lambda x: team if x['Home'] == True else x['Opp'], axis=1)
  pitching_log['Away_Team'] = pitching_log.apply(lambda x: x['Opp'] if x['Home'] == True else team, axis=1)

  pitching_log['Rslt'] = pitching_log['Rslt']\
                .str.split(',')\
                .map(lambda x: x[1])\
                .str.split('-')

  pitching_log['Home Score'] = pitching_log.apply(lambda x: int(x['Rslt'][0]) if x['Home'] == True else int(x['Rslt'][1]), axis = 1)
  pitching_log['Away Score'] = pitching_log.apply(lambda x: int(x['Rslt'][1]) if x['Home'] == True else int(x['Rslt'][0]), axis = 1)

  pitching_log = pitching_log.drop(['Home','Opp','Rslt'], axis=1)

  return pitching_log

import pandas as pd
import numpy as np
from collections import defaultdict
from bisect import bisect_left

def pregame_starter_stats(starts, snapshots):
    """Season-to-date rates for this game's starter through the preceding date."""
    dates = sorted(snapshots)
    rows = []
    for day, group in starts.groupby('game_date'):
        # Snapshots include that day's results. Step back to the most recent earlier date,
        # even after a day off. Skip dates with no earlier snapshot.
        index = bisect_left(dates, pd.Timestamp(day))
        if index == 0:
            continue
        totals = snapshots[dates[index - 1]][['IP', 'HR', 'BB', 'SO', 'HBP', 'ER', 'H']].copy()
        totals['IP'] = totals['IP'].map(change_inning_format)

        # For a debut or zero innings, use pooled league counts from that same snapshot.
        # Taking ratios after pooling weights pitchers by innings.
        prior = totals.sum()
        stats = totals.reindex(group['starting_pitcher']).copy()
        missing = stats['IP'].isna() | (stats['IP'] <= 0)
        stats.loc[missing] = np.tile(prior.to_numpy(), (missing.sum(), 1))
        rows.append(pd.DataFrame({
            'game_pk': group['game_pk'].to_numpy(),
            'fip_starter': ((13*stats.HR + 3*stats.BB - 2*stats.SO + stats.HBP) / stats.IP).to_numpy(),
            'era_starter': (9*stats.ER / stats.IP).to_numpy(),
            'whip_starter': ((stats.BB + stats.H) / stats.IP).to_numpy(),
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=['game_pk', 'fip_starter', 'era_starter', 'whip_starter'])

def rearrange_pitching_stats(original_dict):
    """Regroup daily snapshots into one history per pitcher ID."""
    # Create a new dictionary with default value of an empty dataframe
    new_dict = defaultdict(lambda: pd.DataFrame())

    # Iterate through each date and its corresponding dataframe in the original dictionary
    for date, df in original_dict.items():
        # Iterate through each row in the dataframe
        for index, row in df.iterrows():
          player_id = index
          row_data = row.to_frame().T
          row_data['date'] = date

          new_dict[player_id] = pd.concat([new_dict[player_id], row_data])

    return new_dict

def transform_pitching_logs(team, data, rolling_days = 10):
  """Combine cached relief totals and pregame starter rates for one team's season."""

  try:
    df = data['pitching_logs'][team]

  except Exception:
    df = data['pitching_logs']['FLA']

  starting_pitchers = data['starting_pitchers'][team]
  pitching_days = data['daily_pitching_data']
  pitching_ranges = data['daily_pitching_ranges']

  ##############################################################################
  ##############################################################################

  metrics = ['IP', 'H', 'R', 'ER', 'BB', 'SO', 'HR', 'HBP',
           'AB', '2B', '3B', 'IBB', 'GDP', 'SF']

  # The original team pitching cache uses season game numbers. The starter table
  # adds the MLB game ID used in later joins.
  df1 = df.merge(starting_pitchers, left_on = ['Game'], right_on = ['game'])

  def get_starter(row, reference_data, metrics):
    """Look up one pitcher on one date, preserving missing values for the later row filter."""
    date = row['Date']
    starter = row['starting_pitcher']

    try:
      return reference_data[date].loc[starter].loc[metrics]
    except KeyError:
      return pd.Series([np.nan]*len(metrics), index = metrics)

  new_data = df1.apply(get_starter, args = [pitching_days, metrics], axis = 1)

  new_data.columns = [col + '_starter' for col in new_data.columns]

  df2 = pd.concat([df1, new_data], axis = 1)

  df2['IP'] = df2['IP'].map(change_inning_format)
  df2['IP_starter'] = df2['IP_starter'].map(change_inning_format)

  ##############################################################################
  ##############################################################################

  # Subtract the actual starter's line from the full team line to isolate relief work.
  df2['IP_bullpen'] = df2['IP'] - df2['IP_starter']
  df2['H_bullpen'] = df2['H'] - df2['H_starter']
  df2['R_bullpen'] = df2['R'] - df2['R_starter']
  df2['ER_bullpen'] = df2['ER'] - df2['ER_starter']
  df2['BB_bullpen'] = df2['BB'] - df2['BB_starter']
  df2['SO_bullpen'] = df2['SO'] - df2['SO_starter']
  df2['HR_bullpen'] = df2['HR'] - df2['HR_starter']
  df2['HBP_bullpen'] = df2['HBP'] - df2['HBP_starter']
  df2['AB_bullpen'] = df2['AB'] - df2['AB_starter']
  df2['2B_bullpen'] = df2['2B'] - df2['2B_starter']
  df2['3B_bullpen'] = df2['3B'] - df2['3B_starter']
  df2['IBB_bullpen'] = df2['IBB'] - df2['IBB_starter']
  df2['GDP_bullpen'] = df2['GDP'] - df2['GDP_starter']
  df2['SF_bullpen'] = df2['SF'] - df2['SF_starter']

  df2 = df2[['Date', 'Home_Team', 'Away_Team', 'Home Score', 'Away Score',
       'Game', 'game_pk', 'home_team', 'away_team','starting_pitcher',
       'IP_starter', 'H_starter',
       'R_starter', 'ER_starter', 'BB_starter', 'SO_starter', 'HR_starter',
       'HBP_starter', 'AB_starter', '2B_starter', '3B_starter',
       'IBB_starter', 'GDP_starter', 'SF_starter', 'IP_bullpen', 'H_bullpen',
       'R_bullpen', 'ER_bullpen', 'BB_bullpen', 'SO_bullpen', 'HR_bullpen',
       'HBP_bullpen', 'AB_bullpen', '2B_bullpen', '3B_bullpen', 'IBB_bullpen',
       'GDP_bullpen', 'SF_bullpen']]

  columns_to_cumsum = ['IP_bullpen', 'H_bullpen',
       'R_bullpen', 'ER_bullpen', 'BB_bullpen', 'SO_bullpen', 'HR_bullpen',
       'HBP_bullpen', 'AB_bullpen', '2B_bullpen', '3B_bullpen', 'IBB_bullpen',
       'GDP_bullpen', 'SF_bullpen']

  rolling_names = [x + '_rolling' for x in columns_to_cumsum]
  drop_columns = [x for x in df2.columns if 'starter' in x]

  ##############################################################################
  ##############################################################################

  bullpen = df2.copy()[columns_to_cumsum]

  df2[rolling_names] = bullpen[columns_to_cumsum].rolling(rolling_days).sum()

  df2[columns_to_cumsum] = bullpen[columns_to_cumsum].cumsum()

  df2.drop(drop_columns, axis = 1, inplace = True)

  # This legacy step filters rows before the bullpen lag. Its same-day starter
  # rates are discarded below. Pregame rates come from the earlier snapshot.
  new_data1 = df2.apply(get_starter, args = [pitching_ranges, metrics], axis = 1)

  new_data1.columns = [col + '_starter' for col in new_data1.columns]

  df3 = pd.concat([df2, new_data1], axis = 1)
  df3.dropna(inplace = True)
  df3.drop(['home_team', 'away_team'],
            axis = 1, inplace = True)

  ##############################################################################
  ##############################################################################

  df3['fip_starter'] = df3.apply(fip, args = ['HR_starter', 'BB_starter',
                                            'SO_starter', 'HBP_starter',
                                            'IP_starter'], axis=1)
  df3['era_starter'] = df3.apply(era, args = ['IP_starter', 'ER_starter']
                                              , axis=1)
  df3['whip_starter'] = df3.apply(whip, args = ['BB_starter', 'H_starter',
                                              'IP_starter'], axis=1)

  df3['fip_bullpen'] = df3.apply(fip, args = ['HR_bullpen', 'BB_bullpen',
                                            'SO_bullpen', 'HBP_bullpen',
                                            'IP_bullpen'], axis=1)
  df3['era_bullpen'] = df3.apply(era, args = ['IP_bullpen', 'ER_bullpen'],
                                              axis=1)
  df3['whip_bullpen'] = df3.apply(whip, args = ['BB_bullpen', 'H_bullpen',
                                              'IP_bullpen'], axis=1)

  df3['fip_bullpen_rolling'] = df3.apply(fip, args = ['HR_bullpen_rolling',
                                                      'BB_bullpen_rolling',
                                                      'SO_bullpen_rolling',
                                                      'HBP_bullpen_rolling',
                                                      'IP_bullpen_rolling'],
                                                      axis=1)
  df3['era_bullpen_rolling'] = df3.apply(era, args = ['IP_bullpen_rolling',
                                                      'ER_bullpen_rolling'],
                                                      axis=1)
  df3['whip_bullpen_rolling'] = df3.apply(whip, args = ['BB_bullpen_rolling',
                                                        'H_bullpen_rolling',
                                                        'IP_bullpen_rolling'],
                                                        axis=1)

  ##############################################################################
  ##############################################################################

  stats = ['fip_starter', 'era_starter',	'whip_starter', 'fip_bullpen',
         'era_bullpen', 'whip_bullpen', 'fip_bullpen_rolling',
         'era_bullpen_rolling', 'whip_bullpen_rolling']

  bullpen_stats = [name for name in stats if 'bullpen' in name]
  df4 = df3[['Game', 'game_pk'] + bullpen_stats].copy()

  # Shift only relief metrics. Shifting the starter columns would assign the
  # previous game's pitcher to the current game.
  df4[bullpen_stats] = df4[bullpen_stats].shift(1)
  df4 = df4.merge(pregame_starter_stats(starting_pitchers, pitching_ranges),
                  on='game_pk', validate='one_to_one')
  df4.dropna(inplace=True)

  return df4
