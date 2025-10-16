BASEBALL EXIT VELOCITY PROJECTION — README.txt
Reproducible code and report for projecting MLB-level average exit velocity (EV) into the 2024 season using Bayesian hierarchical models in Stan.

-------------------------------------------------------------------------------
1) PROJECT OVERVIEW
-------------------------------------------------------------------------------
Goal: estimate each hitter’s underlying MLB-level EV and project their average EV if they were to play in MLB in 2024.

We provide two simple baselines and a family of fast Bayesian hierarchical models with partial pooling, time structure, and optional context effects. All code is reproducible and saves per-run artifacts.

-------------------------------------------------------------------------------
2) REPOSITORY LAYOUT
-------------------------------------------------------------------------------
project/
├─ README.txt
├─ requirements.txt
├─ data/
│  ├─ exit_velo_project_data.csv
│  └─ exit_velo_validate_data.csv
├─ src/
│  ├─ cleaning.py (clean_ev + helpers)
│  ├─ split_data.py (make_time_splits + final split helper)
│  ├─ baselines/
│  │  └─ mean_baselines.py (B0/B1 baselines + helpers)
│  ├─ modeling/
│  │  ├─ builder.py (EVStanDataBuilder: data → Stan dict)
|  │  ├─ diagnostics.py (cmdstan diagnose)
│  │  ├─ registry.py (MODEL_CONFIGS M0–M5)
│  │  ├─ runner.py (fit_one_fold, save artifacts)
│  │  ├─ predict.py (predict for year+1)
│  │  └─ utils_io.py (JSON/Parquet helpers)
│  ├─ stan/
│  │  ├─ m0_base.stan
│  │  ├─ m1_pitcher.stan
│  │  ├─ m2_year.stan
│  │  ├─ m3_year_pitchctx.stan
│  │  ├─ m4_year_levelbyyear.stan
│  └─ cli/
│     └─ run_fold.py
│  └─ plots/
│     └─ figs.py
│     └─ validation_plot.py
│     └─ calibration_2023.py
├─ notebooks/
│  ├─ 00_eda.ipynb
│  ├─ 10_baselines.ipynb
│  └─ 20_hier_models_cv.ipynb

-------------------------------------------------------------------------------
3) DATA
-------------------------------------------------------------------------------
Required columns in exit_velo_project_data.csv:
- exit_velo, season, age, batter_id
- Used by some models: pitcher_id, level_abbr, hit_type, pitch_group (FB, OS, BB), batter_hand (R, L, S), pitcher_hand (R, L)

Validate file for 2024 projections:
- exit_velo_validate_data.csv with: batter_id, age (no season column by design)

Note: MLB 2020 season was shortened and there was no minor league season. Keep this in mind for CV interpretation.

-------------------------------------------------------------------------------
4) ENVIRONMENT SETUP
-------------------------------------------------------------------------------
Python environment
  python -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt

Install CmdStan (first time)
  python -c "import cmdstanpy as c; c.install_cmdstan()"
  (or set CMDSTAN to an existing CmdStan path)

Minimum packages: numpy, pandas, matplotlib, cmdstanpy

-------------------------------------------------------------------------------
4) RERUN
-------------------------------------------------------------------------------

python -m src.cli.run_fold --model M0 --year 2023 --save_root run ... --make_preds (see args in run_fold.py)

I kept all artifacts in the run/ directory if you want to see intermediate results, except the chains for size reasons.
Same for the training data that I deleted from the data/ repo for size reasons. If you want to rerun the project, you need to re-download the data.

-------------------------------------------------------------------------------
5) BASELINES
-------------------------------------------------------------------------------
Baseline-0 (B0): MLB-wide mean
- Train on MLB rows ≤ Y, predict a constant MLB mean EV for Y+1.

Baseline-1 (B1): Per-batter last MLB mean or minors + delta
- If a batter has MLB history ≤ Y: use last-season MLB mean.
- Else: use minor-league mean plus a learned minors→MLB delta (from players who played MLB and minor leagues in training).

Run via src/baselines/mean_baselines.py. Returns per-batter predictions and MAE.

-------------------------------------------------------------------------------
7) HIERARCHICAL MODELS (M0–M5)
-------------------------------------------------------------------------------
All models use a Normal likelihood on grouped cell means with sd scaled by 1/sqrt(n_c).

M0: Base — global intercept, linear time trend, age + age^2, batter RE, level offsets
M1: M0 + pitcher random intercepts
M2: M0 + year random intercepts
M3: M2 + pitch context fixed effects (pitch group; batter/pitcher handedness with switch-hitter handling)
M4: M2 + level-by-year random refinement (time-varying minors↔MLB)

Pick the model with --model Mx. See src/modeling/registry.py.

-------------------------------------------------------------------------------
8) CROSS-VALIDATION (TIME-SPLIT)
-------------------------------------------------------------------------------
For each fold (Y+1 in {2020, 2021, 2022, 2023}):
- Train: seasons ≤ Y
- Test: season = Y+1
- Metrics: MAE and weighted MAE on MLB rows

In practice, for the project, I used exclusively 2023 as the test year for all CV runs.

-------------------------------------------------------------------------------
9) FINAL TRAINING AND 2024 PROJECTIONS
-------------------------------------------------------------------------------
1) Final fit: train on all seasons ≤ 2023 with the M0 model.
2) Project 2024 using exit_velo_validate_data.csv (batter_id, age):
   - season_t = 0
   - set level_abbr = "mlb"
   - keep age and derive age_c, age_c2

-------------------------------------------------------------------------------
10) SAVED ARTIFACTS PER RUN
-------------------------------------------------------------------------------
runs/<MODEL>_Y<YEAR>_<timestamp>/
- config.json                 (all settings and cleaning report)
- stan_data.json              (Stan data, JSON-safe)
- aux.json                    (ID maps: batters, pitchers, years, levels)
- aggregated_train.parquet    (grouped cells used for likelihood)
- summary_core.csv            (key parameters)
- summary_full.csv            (all parameters; large)
- diagnostics.txt             (cmdstan diagnose output)
- cmdstan_csv/                (raw CmdStan chain CSVs)
- optional:
  - draws_fixed.parquet       (fixed-effect draws only)
  - re_means.json             (posterior means for large RE arrays)

Control size via flags: --save_draws and --save_full_summary.

-------------------------------------------------------------------------------
11) FIGURES AND PLOTS
-------------------------------------------------------------------------------
- Baseline scatter plots and CV fold summaries: notebooks/10_baselines.ipynb
- Model scatter plots and MAE tables: notebooks/20_hier_models_cv.ipynb
- EV distributions by batter and EV vs age-by-level utilities included in notebooks
- other plots from the plots/figs.py script
- Save final figures to reports/figures/

-------------------------------------------------------------------------------
12) REPRODUCIBILITY NOTES AND CHOICES
-------------------------------------------------------------------------------
- Cleaning: clean_ev drops missing EV, removes bunts (configurable), applies ev_min and ev_cap.
- Grouping: fit on cell means ybar_c with Normal likelihood and sd sigma/sqrt(n_c).
- Season centering: within each fold, center season_t so that (Y+1) maps to 0.
- Age curve: quadratic (age, age^2); splines/plateau are easy to add later.
- 2020 caveat: shortened MLB, no minors; affects CV interpretation.

-------------------------------------------------------------------------------
13) PERFORMANCE AND TROUBLESHOOTING
-------------------------------------------------------------------------------
- Parallelism: parallel_chains = chains. Set --chains to your CPU core count.
- Tuning: Use --adapt 0.98 and --maxdepth 12. If many “max treedepth” hits, raise to 13–15.
- Pitcher RE cost: adding pitcher random intercepts (M1/M5) increases dimension; start with smaller warmup, then scale up.
- Convergence: Check R_hat < 1.01 and effective sample sizes. If a chain collapses, try another seed and/or stronger priors on tau scales (e.g., tau_pitcher ~ normal(0, 2)).
- CmdStan install: ensure a modern C++ toolchain; either install via cmdstanpy or set CMDSTAN environment variable.
- macOS arm64: supported; first compile is the slowest step.
