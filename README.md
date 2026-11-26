# Can we predict rate of penetration from open drilling data?

Rolling-depth backtest of ROP prediction on Utah FORGE well 58-32, later compared with
Nigerian onshore rig reports.

## Method
At each origin depth the models train only on footage drilled above it, predict the next
500 ft, and are scored. The origin then moves down 500 ft. Later data is never used for training.

## Baselines
Persistence (last 100 ft), Bingham (1964), Maurer (1962), generalised power law,
Bourgoyne & Young (1974, reduced) and Teale (1965) specific energy. Each physics model is
fitted on all history and on the last 300 ft only. See `src/baselines.py`.

## Run
```
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
cd src
python load_forge.py           # clean the data
python backtest.py             # run all baselines in the rolling backtest
```

## Data
Utah FORGE, "Drilling Data for Student Competition", well 58-32 processed Pason log.
DOI: 10.15121/1495411. Licence: CC BY 4.0.
