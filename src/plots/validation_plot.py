# --- paths -------------------------------------------------------------------
PRED_CSV  = "run/M0_2024/preds_M0_2024.csv"          # from your CLI run
VAL_CSV   = "data/exit_velo_validate_data.csv"                 # has: batter_id, age
TRAIN_CSV = "data/exit_velo_project_data.csv"        # raw training data

OUT_TEX   = "outputs/sample_predictions_10.tex"
OUT_FIG   = "outputs/validation_overview.png"

# --- load --------------------------------------------------------------------
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
os.makedirs(os.path.dirname(OUT_TEX), exist_ok=True)

preds  = pd.read_csv(PRED_CSV)        # expects: batter_id, season, pred_ev_mean, pred_ev_p05, pred_ev_p95, seen_in_train
val    = pd.read_csv(VAL_CSV)         # expects: batter_id, age
train  = pd.read_csv(TRAIN_CSV)       # expects: batter_id, season, exit_velo, level_abbr

# --- merge age into predictions ---------------------------------------------
df = preds.merge(val, on="batter_id", how="left")

# --- LaTeX table (10 rows, force ≥1 unseen if possible) ---------------------
rng = np.random.default_rng(123)
df_unseen = df[df["seen_in_train"] == False]
df_seen   = df[df["seen_in_train"] == True]

rows = []
if len(df_unseen) > 0:
    rows.append(df_unseen.sample(n=1, random_state=123))  # ensure one unseen
remaining = 10 - len(rows)
pool = pd.concat([df_seen, df_unseen.drop(rows[0].index if rows else [])], ignore_index=False)
if remaining > 0 and not pool.empty:
    take_more = pool.sample(n=min(remaining, len(pool)), random_state=456)
    rows.append(take_more)

take = (pd.concat(rows).sample(frac=1, random_state=789)  # shuffle
        if rows else df.sample(n=min(10, len(df)), random_state=123)).copy()

take = take[["batter_id","age","pred_ev_mean","pred_ev_p05","pred_ev_p95","seen_in_train"]]
for c in ["age","pred_ev_mean","pred_ev_p05","pred_ev_p95"]:
    take[c] = take[c].astype(float).round(2)

latex_str = take.to_latex(index=False,
                          column_format="lrrrrr",
                          caption="Sample of 10 predicted MLB EV values for validation batters (ensuring ≥1 unseen if available).",
                          label="tab:pred_sample",
                          longtable=False,
                          float_format="%.2f")
with open(OUT_TEX, "w") as f:
    f.write(latex_str)

print("LaTeX table written →", OUT_TEX)
print(latex_str)

# --- Build delta vs last MLB for hitters with MLB history --------------------
if "level_abbr" in train.columns:
    train["level_abbr"] = train["level_abbr"].astype(str).str.lower().str.strip()
    train_mlb = train[train["level_abbr"] == "mlb"].copy()
else:
    train_mlb = pd.DataFrame(columns=train.columns)

if not train_mlb.empty:
    # last MLB season per batter
    last_rows = (train_mlb
                 .sort_values(["batter_id","season"])
                 .groupby("batter_id", as_index=False)
                 .tail(1))[["batter_id","season"]]
    last_mlb_ev = (train_mlb.merge(last_rows, on=["batter_id","season"], how="inner")
                          .groupby("batter_id", as_index=False)["exit_velo"]
                          .mean()
                          .rename(columns={"exit_velo":"last_mlb_ev"}))
    comp = df.merge(last_mlb_ev, on="batter_id", how="inner").copy()
    comp["delta_pred_minus_last_mlb"] = comp["pred_ev_mean"] - comp["last_mlb_ev"]
else:
    comp = pd.DataFrame(columns=["delta_pred_minus_last_mlb"])

# --- Side-by-side plots ------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4))

# (1) Predicted MLB EV histogram
axs[0].hist(df["pred_ev_mean"].astype(float), bins="auto", edgecolor="k", alpha=0.8)
axs[0].set_xlabel("Predicted MLB mean EV (mph)")
axs[0].set_ylabel("Count")
axs[0].set_title("Predicted MLB EV – Validation Roster")

# (2) Delta (prediction − last MLB EV) histogram or fallback text
if not comp.empty and comp["delta_pred_minus_last_mlb"].notna().any():
    axs[1].hist(comp["delta_pred_minus_last_mlb"].astype(float), bins="auto", edgecolor="k", alpha=0.8)
    axs[1].axvline(0, color="k", linestyle="--", linewidth=1)
    axs[1].set_xlabel("Pred − Last MLB EV (mph)")
    axs[1].set_ylabel("Count")
    axs[1].set_title("Prediction vs Last MLB Season (Δ)")
else:
    axs[1].axis("off")
    axs[1].text(0.5, 0.5,
                "No MLB history overlap\nfor validation batters.\nDelta plot unavailable.",
                ha="center", va="center", fontsize=11)

plt.tight_layout()
os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
plt.savefig(OUT_FIG, dpi=150)
plt.show()
print("Saved figure →", OUT_FIG)
