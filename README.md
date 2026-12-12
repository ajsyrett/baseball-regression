# Baseball regression

Notebook experiments for predicting MLB home-team wins from batting, starting
pitcher, bullpen, scoring, and team-record features.

## Run locally

Use Python 3.12. From the repository root on Windows PowerShell, run

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m jupyterlab
```

On macOS or Linux, use `.venv/bin/python` in place of
`.venv\Scripts\python.exe`.

Open [Model experiments](notebooks/model_experiments.ipynb) first. It reads
`pybaseball data/all_games.xlsx` from the supplied project data, calculates
home-minus-away features, and evaluates logistic regression and gradient
boosting on the latest season in that workbook. Earlier seasons form the
training set. To run the optional neural network, install TensorFlow in the
same environment and set `run_neural_network = True` in the notebook.

## Historical data workflows

Keep the supplied data folder beside this README, with the year folders intact.
The workbook and season caches are excluded from Git. A fresh clone needs a
local copy of that data to reproduce the historical results. Open pickle files
only from a source you trust.

| Notebook | Inputs and outputs |
| --- | --- |
| [Run variability](notebooks/run_variability.ipynb) | Fetches regular-season schedules and scores from the MLB Stats API and regenerates each season’s `coefficients.pkl`. |
| [Historical game logs](notebooks/historical_game_logs.ipynb) | Combines the supplied 2008–2023 season caches, excluding 2020. Set `rebuild_2023 = True` to refresh the 2023 cache using live batting logs. Exports `historical_games_rebuilt.xlsx`, an intermediate workbook. The supplied modeling workbook already contains team-record features. |
| [Season team logs](notebooks/season_team_logs.ipynb) | Fetches batting logs and reads local pitching and coefficients caches for 2024. Regenerates `2024/team_logs.pkl` and `2024/2024_games.xlsx`. |

The live notebooks fetch scores and batting lines from the MLB Stats API.
Batting and pitching features join by MLB game ID. Existing coefficients
caches still join through the pitching cache’s season game numbers. Regenerating
coefficients uses the scores from the perspective of the team being modeled,
which corrects the home-game score reversal in the original notebook.
