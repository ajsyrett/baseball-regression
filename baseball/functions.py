import pandas as pd
from pybaseball import schedule_and_record


teams = ['SEA', 'MIA', 'TBR', 'MIL', 'LAD', 'ARI', 'OAK', 'PHI', 'KCR', 'HOU',
         'DET', 'WSN', 'CIN', 'CHC', 'NYY', 'SDP', 'COL', 'CLE', 'TEX', 'LAA',
         'CHW', 'ATL', 'BAL', 'SFG', 'PIT', 'MIN', 'STL', 'NYM', 'TOR', 'BOS']

#######################################################################################################################
#######################################################################################################################

def get_expected_wins(df, column, full_df):

  temp_df = full_df.copy()

  date = df['Date']
  season = date.year
  team = df[column]

  temp_df = temp_df[temp_df['Date'].dt.year == season]

  runs_scored = temp_df.query('Date < @date and Home_Team == @team')[['Home Score']].sum().iloc[0] + temp_df.query('Date < @date and Away_Team == @team')[['Away Score']].sum().iloc[0]
  runs_allowed = temp_df.query('Date < @date and Home_Team == @team')[['Away Score']].sum().iloc[0] + temp_df.query('Date < @date and Away_Team == @team')[['Home Score']].sum().iloc[0]

  expected_wins_home = runs_scored**1.83 / ((runs_scored**1.83) + (runs_allowed**1.83))

  return expected_wins_home

#######################################################################################################################
#######################################################################################################################


def get_records(year, team):

  today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
  data = schedule_and_record(year, team)

  string_dates = data['Date']\
    .str.replace(' (1)', '')\
    .str.replace(' (2)', '')\
    .str.replace(' (3)', '')\
    .map(lambda x: x + f' {year}')

  data1 = data\
    .assign(Date = pd.to_datetime(string_dates, format= "%A, %b %d %Y"))\
    .query(f'Date < "{today}"')\
    .assign(wins = lambda x: x['W-L'].map(lambda y: int(y.split('-')[0])),
            losses = lambda x: x['W-L'].map(lambda y: int(y.split('-')[1])),
            win_pct = lambda x: x['wins'] / (x['wins'] + x['losses']))\
    .assign(win_pct = lambda x: x['win_pct'].shift(1))\
    [['Tm', 'Date', 'win_pct']]\
    .dropna()

  return data1

#######################################################################################################################
#######################################################################################################################

# W1/L1 = (RPG1/RPG2)^a (SLG1/SLG2)^b
# where
# a = 0.723 (RPG1 + RPG2)^.373
# and b = 0.977 (RPG1 + RPG2)^( -.947)

def whisnant(df):

  RPG1 = df['RPG_home']
  RPG2 = df['RPG_away']

  SLG1 = df['SLG_home']
  SLG2 = df['SLG_away']

  a = 0.723*(RPG1 + RPG2)**.373
  b = 0.977*(RPG1 + RPG2)**-.947

  return (RPG1/RPG2)**a*(SLG1/SLG2)**b
