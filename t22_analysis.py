"""
Topic 22 : Night-Time Policing in Indian Cities
            Deployment, Vulnerability and Service-Delivery Gaps
File      : t22_analysis.py
Purpose   : End-to-end analytics study -- exploration, veracity audit,
            preprocessing, integration, reduction, transformation, OLAP,
            hypothesis tests, visualisation and a risk-based framework.

Run order :  python t22_generate_data.py   (creates data/raw/*)
             python t22_analysis.py        (everything else)
All figures go to ./figures and the processed tables to ./data/processed.
"""
import os
import sys
import json
import difflib
import warnings
import numpy as np
import pandas as pd
import pywt
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression, LinearRegression
from sklearn.preprocessing import (StandardScaler, RobustScaler, MinMaxScaler,
                                   OneHotEncoder, TargetEncoder)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score)
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.tree import DecisionTreeClassifier

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..")]   # common/ inside this folder or one level up
from common.style import set_style, save, header, sub, C, CAT, SEQ, DIV  # noqa: E402

warnings.filterwarnings("ignore")
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)
pd.set_option("display.precision", 2)

ROLL_NO = 12413003
np.random.seed(ROLL_NO)
set_style()

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw")
PROC = os.path.join(BASE, "data", "processed")
FIG = os.path.join(BASE, "figures")
os.makedirs(PROC, exist_ok=True)

NIGHT_HOURS = [22, 23, 0, 1, 2, 3, 4, 5]          # 22:00 to 05:59
SLA_MIN = 15                                       # arrival target used here
NIGHT_C, DAY_C = C["blue"], C["orange"]

# =============================================================================
# 1. PROBLEM FORMULATION
# =============================================================================
header("1. PROBLEM FORMULATION")
print("""Business question : Are Indian city police stations deployed and equipped
                    well enough at night, and where do the gaps hurt most?
Universe           : All urban police stations in 10 large Indian cities and
                    every Dial-112 (ERSS) call they received in calendar 2025.
Sample             : 150 stations (12-20 per city) and their 2025 call log
                    (synthetic, seed = roll no. 12413003).
Unit of analysis   : (a) the call, (b) the station-night.
Hypotheses
  H1 : Mean night-time arrival time differs across area types (ANOVA).
  H2 : SLA breach (> 15 min) is associated with time band, night vs day (chi-sq).
  H3 : Stations with more night officers per lakh people have a lower
       90th-percentile night arrival time (Pearson r < 0).
  H4 : Crimes against women form a larger share of night calls where street-
       light coverage is below the median (chi-sq on 2x2).""")

# =============================================================================
# 2. DATA EXPLORATION -- structured CSV + semi-structured JSON
# =============================================================================
header("2. DATA EXPLORATION (CSV + JSON)")
stations_raw = pd.read_csv(os.path.join(RAW, "stations_master.csv"))
audit_raw = pd.read_csv(os.path.join(RAW, "ngo_safety_audit.csv"))
with open(os.path.join(RAW, "erss_night_calls_2025.json")) as f:
    blob = json.load(f)

print(f"JSON top-level keys : {list(blob.keys())}")
print(f"One raw JSON record :\n{json.dumps(blob['records'][0], indent=2)}")

# flatten the nested JSON -> one column per leaf (event.category etc.)
calls_raw = pd.json_normalize(blob["records"], sep="_")
print(f"\nShapes  stations {stations_raw.shape} | calls {calls_raw.shape} "
      f"| audit {audit_raw.shape}")
sub("Station master: data types")
print(stations_raw.dtypes.value_counts().to_string())
sub("Station master: summary of key numeric columns")
print(stations_raw[["area_km2", "resident_pop_k", "night_shift_officers",
                    "night_pcr_vehicles", "streetlight_coverage_pct",
                    "cctv_cameras"]].describe().T.round(1).to_string())
sub("Call log: flattened columns")
print(list(calls_raw.columns))
sub("Call log: category counts")
print(calls_raw["event_category"].value_counts().to_string())

# =============================================================================
# 3. VERACITY AUDIT
# =============================================================================
header("3. VERACITY AUDIT")
calls_raw["ts"] = pd.to_datetime(calls_raw["ts"])
arr = calls_raw["response_arrival_min"]
checks = {
    "Duplicate call_id rows": calls_raw.duplicated("call_id").sum(),
    "Arrival time missing (unattended/cancelled)": arr.isna().sum(),
    "Arrival = 999 (sentinel code)": (arr == 999).sum(),
    "Arrival negative (clock error)": (arr < 0).sum(),
    "Arrival earlier than dispatch": ((arr >= 0) & (arr < calls_raw["response_dispatch_min"])).sum(),
    "Caller gender missing": calls_raw["caller_gender"].isna().sum(),
    "Timestamps outside 2025": (calls_raw["ts"].dt.year != 2025).sum(),
    "Calls with unknown station code": (~calls_raw["ps_code"].isin(stations_raw.station_id)).sum(),
    "Station: streetlight coverage > 100 %": (stations_raw.streetlight_coverage_pct > 100).sum(),
    "Station: area_km2 > 150 (likely hectares)": (stations_raw.area_km2 > 150).sum(),
}
veracity = pd.DataFrame({"issue": checks.keys(), "rows": checks.values()})
veracity["pct"] = (100 * veracity.rows / np.where(veracity.issue.str.startswith("Station"),
                                                  len(stations_raw), len(calls_raw))).round(2)
print(veracity.to_string(index=False))
sub("Missing values in station master")
print(stations_raw.isna().sum()[lambda s: s > 0].to_string())

# --- fixes ------------------------------------------------------------------
calls = calls_raw.drop_duplicates("call_id").copy()
bad = (calls.response_arrival_min == 999) | (calls.response_arrival_min < 0) | \
      (calls.response_arrival_min < calls.response_dispatch_min)
calls.loc[bad, "response_arrival_min"] = np.nan          # unusable -> missing
calls["hour"] = calls.ts.dt.hour
calls["month"] = calls.ts.dt.month
calls["quarter"] = "Q" + calls.ts.dt.quarter.astype(str)
calls["band"] = np.where(calls.hour.isin(NIGHT_HOURS), "Night", "Day")
calls["breach"] = (calls.response_arrival_min > SLA_MIN).astype(float)
calls.loc[calls.response_arrival_min.isna(), "breach"] = np.nan

st = stations_raw.copy()
st.loc[st.area_km2 > 150, "area_km2"] = st.area_km2 / 100       # hectares -> km2
st.loc[st.streetlight_coverage_pct > 100, "streetlight_coverage_pct"] = np.nan
print(f"\nAfter cleaning: {len(calls):,} unique calls, "
      f"{calls.response_arrival_min.notna().sum():,} with a valid arrival time.")

# =============================================================================
# 4. MISSING-VALUE IMPUTATION -- Mean / Median / k-NN / Regression
# =============================================================================
header("4. MISSING-VALUE IMPUTATION (masking experiment)")
TARGETS = ["streetlight_coverage_pct", "cctv_cameras", "women_officers_night",
           "night_pcr_vehicles"]
HELPERS = ["area_km2", "resident_pop_k", "slum_pct", "nightlife_index",
           "night_shift_officers"]
X_imp = pd.concat([st[TARGETS + HELPERS],
                   pd.get_dummies(st.area_type, prefix="at", dtype=float)], axis=1)


def impute(df, method):
    """Return an imputed copy of df using one of four methods."""
    if method in ("Mean", "Median"):
        imp = SimpleImputer(strategy=method.lower())
        return pd.DataFrame(imp.fit_transform(df), columns=df.columns)
    mu, sd = df.mean(), df.std()                 # scale so distances are fair
    z = (df - mu) / sd
    if method == "k-NN (k=5)":
        out = KNNImputer(n_neighbors=5, weights="distance").fit_transform(z)
    else:  # Regression (iterative, Bayesian ridge)
        out = IterativeImputer(estimator=BayesianRidge(), max_iter=25,
                               random_state=ROLL_NO % 1000).fit_transform(z)
    return pd.DataFrame(out, columns=df.columns) * sd + mu


# hide 20 % of the known values, impute, compare with the truth (20 repeats)
METHODS = ["Mean", "Median", "k-NN (k=5)", "Regression"]
rmse = {m: {t: [] for t in TARGETS} for m in METHODS}
rng = np.random.RandomState(ROLL_NO % 10000)
for rep in range(20):
    masked = X_imp.copy()
    hidden = {}
    for t in TARGETS:
        known = masked.index[masked[t].notna()]
        h = rng.choice(known, int(0.2 * len(known)), replace=False)
        hidden[t] = (h, masked.loc[h, t].values)
        masked.loc[h, t] = np.nan
    for m in METHODS:
        filled = impute(masked, m)
        for t in TARGETS:
            h, truth = hidden[t]
            rmse[m][t].append(np.sqrt(np.mean((filled.loc[h, t].values - truth) ** 2)))
imp_tbl = pd.DataFrame({m: {t: np.mean(v) for t, v in rmse[m].items()} for m in METHODS}).T
imp_tbl["Mean RMSE / SD"] = (imp_tbl / X_imp[TARGETS].std()).mean(axis=1)
print(imp_tbl.round(2).to_string())
best = imp_tbl["Mean RMSE / SD"].idxmin()
print(f"\nLowest normalised error: {best}  -> used to fill the station master.")
filled = impute(X_imp, best)
for t in TARGETS:
    st[t] = filled[t].round(1)
st["night_pcr_vehicles"] = st.night_pcr_vehicles.round().clip(lower=1)
st["women_officers_night"] = st.women_officers_night.round().clip(lower=0)
st["cctv_cameras"] = st.cctv_cameras.round().clip(lower=0)

fig, ax = plt.subplots(figsize=(7, 3.2))
vals = imp_tbl["Mean RMSE / SD"]
ax.barh(vals.index, vals.values, color=[C["grey"]] * 3 + [C["blue"]]
        if best == "Regression" else [C["blue"] if i == best else C["grey"] for i in vals.index],
        height=0.55)
for i, v in enumerate(vals.values):
    ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8, color=C["ink"])
ax.set_xlabel("Average RMSE across 4 columns, in standard-deviation units (lower is better)")
ax.set_title("Fig 22.1  Imputation accuracy on 20 masking runs")
ax.grid(axis="x", color="#ececec"); ax.grid(axis="y", visible=False)
ax.invert_yaxis()
save(fig, FIG, "t22_fig01_imputation_rmse.png")

# =============================================================================
# 5. OUTLIER DETECTION -- Z-score vs Tukey IQR fences
# =============================================================================
header("5. OUTLIER DETECTION (Z-score vs Tukey IQR)")
night = calls[(calls.band == "Night") & calls.response_arrival_min.notna()].copy()
x = night.response_arrival_min
z = (x - x.mean()) / x.std()
q1, q3 = x.quantile([0.25, 0.75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
night["out_z"] = z.abs() > 3
night["out_iqr"] = (x < lo) | (x > hi)
print(f"Night arrival times: n = {len(x):,}, mean = {x.mean():.1f}, median = "
      f"{x.median():.1f}, skew = {stats.skew(x):.2f}")
print(f"Z-score rule |z| > 3  : {night.out_z.sum():4d} outliers  (cut-off {x.mean() + 3 * x.std():.1f} min)")
print(f"Tukey fences          : {night.out_iqr.sum():4d} outliers  (fences {lo:.1f} / {hi:.1f} min)")
print(f"Flagged by both       : {(night.out_z & night.out_iqr).sum():4d}")
lx = np.log(x)
lz = (lx - lx.mean()) / lx.std()
print(f"On log scale |z| > 3  : {(lz.abs() > 3).sum():4d}  (skew after log = {stats.skew(lx):.2f})")
print("Reading: the data are right-skewed, so the mean+3SD cut-off sits far out and\n"
      "misses long waits that the IQR fence catches. These long waits are real\n"
      "service failures, not errors -- they are flagged, NOT deleted.")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, col, name, cut in [(axes[0], "out_z", "Z-score  |z| > 3", x.mean() + 3 * x.std()),
                           (axes[1], "out_iqr", "Tukey  Q3 + 1.5 IQR", hi)]:
    ax.hist(x[~night[col]], bins=60, color=C["grey"], alpha=0.8, label="kept")
    ax.hist(x[night[col]], bins=30, color=C["red"], label="flagged")
    ax.axvline(cut, color=C["ink"], lw=1, ls="--")
    ax.text(cut + 0.8, ax.get_ylim()[1] * 0.85, f"{cut:.1f} min\n{night[col].sum()} flagged",
            fontsize=8, color=C["ink"])
    ax.set_title(name); ax.set_xlabel("Night arrival time (min)")
axes[0].set_ylabel("Calls"); axes[1].legend(loc="center right")
fig.suptitle("Fig 22.2  Same data, two outlier rules", x=0.06, y=1.04, ha="left",
             fontweight="bold", fontsize=10)
save(fig, FIG, "t22_fig02_outliers_z_vs_iqr.png")

# =============================================================================
# 6. NOISE SMOOTHING BY BINNING
# =============================================================================
header("6. NOISE SMOOTHING BY BINNING (equal-frequency, 5 bins)")
sl = st.streetlight_coverage_pct.sort_values().reset_index(drop=True)
bins = pd.qcut(sl, q=5, labels=False)
by_mean = sl.groupby(bins).transform("mean")
by_median = sl.groupby(bins).transform("median")
lo_b, hi_b = sl.groupby(bins).transform("min"), sl.groupby(bins).transform("max")
by_bound = np.where((sl - lo_b) <= (hi_b - sl), lo_b, hi_b)
demo = pd.DataFrame({"raw": sl, "bin": bins + 1, "by_mean": by_mean.round(1),
                     "by_median": by_median, "by_boundary": by_bound})
print(demo.iloc[::15].to_string(index=False))
print(f"Variance raw {sl.var():.1f} -> by bin means {by_mean.var():.1f}")
st["streetlight_band"] = pd.qcut(st.streetlight_coverage_pct, 5,
                                 labels=["Very low", "Low", "Medium", "High", "Very high"])

# hourly call counts are noisy too -- 3-hour moving average for the charts
hourly = calls.groupby("hour").size()
hourly_smooth = hourly.reindex(list(range(21, 24)) + list(range(24)) + [0, 1, 2]).rolling(3, center=True).mean()

# =============================================================================
# 7. STATION-LEVEL FEATURES FROM THE CALL LOG
# =============================================================================
header("7. FEATURE ENGINEERING (station-night level)")
g_n = calls[calls.band == "Night"].groupby("ps_code")
g_d = calls[calls.band == "Day"].groupby("ps_code")
feat = pd.DataFrame({
    "night_calls": g_n.size(),
    "night_median_arrival": g_n.response_arrival_min.median(),
    "night_p90_arrival": g_n.response_arrival_min.quantile(0.9),
    "night_breach_rate": g_n.breach.mean(),
    "day_breach_rate": g_d.breach.mean(),
    "caw_share_night": g_n.apply(lambda d: (d.event_category == "Crime against women").mean()),
    "female_caller_night": g_n.apply(lambda d: (d.caller_gender == "F").mean()),
    "unattended_night": g_n.apply(lambda d: d.response_status.ne("closed").mean()),
}).reset_index().rename(columns={"ps_code": "station_id"})
st = st.merge(feat, on="station_id", how="left")
st["night_calls_per_lakh"] = st.night_calls / (st.night_pop_k / 100)
st["officers_per_lakh_night"] = st.night_shift_officers / (st.night_pop_k / 100)
st["officers_per_10km2"] = st.night_shift_officers / st.area_km2 * 10
st["pcr_per_10km2"] = st.night_pcr_vehicles / st.area_km2 * 10
st["women_officer_share"] = st.women_officers_night / st.night_shift_officers
print(st[["night_calls", "night_calls_per_lakh", "night_p90_arrival", "night_breach_rate",
          "officers_per_lakh_night", "caw_share_night"]].describe().T.round(2).to_string())

# =============================================================================
# 8. MULTI-SOURCE INTEGRATION + ENTITY / CONFLICT RESOLUTION
# =============================================================================
header("8. SCHEMA INTEGRATION WITH THE NGO AUDIT")
print("Schema mapping (NGO -> master):")
print("  PoliceStation -> station_name (needs normalising)  | City -> city (aliases)")
print("  population_lakh -> resident_pop_k  (x100, unit conflict)")
print("  streetlights_working_pct vs streetlight_coverage_pct (value conflict)")
CITY_FIX = {"new delhi": "Delhi", "bombay": "Mumbai", "bangalore": "Bengaluru",
            "calcutta": "Kolkata", "madras": "Chennai"}


def norm_name(s):
    s = str(s).lower().replace(".", " ")
    for w in ["police station", "thana", "p s", " ps", "ps "]:
        s = s.replace(w, " ")
    return " ".join(s.split())


aud = audit_raw.copy()
aud["city_std"] = aud.City.str.lower().map(CITY_FIX).fillna(aud.City.str.title())
aud["key"] = aud.city_std + "|" + aud.PoliceStation.map(norm_name)
st["key"] = st.city + "|" + st.station_name.map(norm_name)
exact = aud.key.isin(st.key)
print(f"\nExact key matches after normalising: {exact.sum()} of {len(aud)}")
# fuzzy fallback for anything left over (within the same city only)
for i in aud.index[~exact]:
    cands = st.key[st.city == aud.at[i, "city_std"]].tolist()
    m = difflib.get_close_matches(aud.at[i, "key"], cands, n=1, cutoff=0.8)
    if m:
        aud.at[i, "key"] = m[0]
print(f"Matches after fuzzy step         : {aud.key.isin(st.key).sum()} of {len(aud)}")

# conflict 1: repeat audits -> keep the latest visit for each station
dup_n = aud.duplicated("key", keep=False).sum()
aud = aud.sort_values("audit_month").drop_duplicates("key", keep="last")
print(f"Repeat audits found: {dup_n} rows -> kept latest, {len(aud)} stations remain")
# conflict 2: population units
aud["ngo_pop_k"] = aud.population_lakh * 100
merged = st.merge(aud[["key", "felt_unsafe_after_10pm_pct", "women_felt_unsafe_pct",
                       "streetlights_working_pct", "patrol_seen_last_week_pct",
                       "ngo_pop_k", "respondents"]], on="key", how="left")
pop_gap = ((merged.ngo_pop_k - merged.resident_pop_k) / merged.resident_pop_k * 100)
light_gap = merged.streetlights_working_pct - merged.streetlight_coverage_pct
print(f"Population: NGO figure is {pop_gap.mean():+.1f}% vs master on average "
      f"(after lakh->thousand fix). Master kept as authoritative.")
print(f"Streetlights: NGO 'working' is {light_gap.mean():+.1f} points vs official "
      f"'coverage'. Kept both -- they measure different things.")
print(f"Stations with no audit record: {merged.felt_unsafe_after_10pm_pct.isna().sum()}")
st = merged.drop(columns=["ngo_pop_k"])

# =============================================================================
# 9. REDUNDANCY TESTS -- Pearson r and chi-square
# =============================================================================
header("9. REDUNDANCY ANALYSIS")
pairs = [("resident_pop_k", "night_pop_k"), ("sanctioned_strength", "actual_strength"),
         ("actual_strength", "night_shift_officers"),
         ("streetlight_coverage_pct", "streetlights_working_pct"),
         ("felt_unsafe_after_10pm_pct", "women_felt_unsafe_pct")]
for a, b in pairs:
    d = st[[a, b]].dropna()
    r, p = stats.pearsonr(d[a], d[b])
    verdict = "REDUNDANT (|r|>0.9)" if abs(r) > 0.9 else "keep both"
    print(f"  r({a}, {b}) = {r:+.3f}  p = {p:.1e}  -> {verdict}")
print("Decision: for modelling keep night_pop_k (drop resident_pop_k), keep\n"
      "actual_strength (drop sanctioned_strength) and use one perception score\n"
      "(felt_unsafe_after_10pm_pct). night_shift_officers is kept because it is\n"
      "the policy lever itself, even though it tracks actual_strength closely.")

ct = pd.crosstab(st.area_type, st.pink_patrol)
chi2, p, dof, _ = stats.chi2_contingency(ct)
cv = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
print(f"\nchi-sq area_type x pink_patrol: chi2 = {chi2:.2f}, dof = {dof}, p = {p:.4f}, "
      f"Cramer's V = {cv:.2f}")
print(ct.to_string())

corr_cols = ["night_pop_k", "area_km2", "nightlife_index", "slum_pct",
             "streetlight_coverage_pct", "officers_per_lakh_night", "pcr_per_10km2",
             "night_calls_per_lakh", "night_p90_arrival", "night_breach_rate",
             "caw_share_night", "felt_unsafe_after_10pm_pct"]
cm = st[corr_cols].corr()
labels = ["Night pop.", "Area", "Nightlife", "Slum %", "Streetlight %",
          "Officers/lakh", "PCR/10 km²", "Calls/lakh", "P90 arrival",
          "Breach rate", "CAW share", "Felt unsafe %"]
fig, ax = plt.subplots(figsize=(7.4, 6.2))
cmap = LinearSegmentedColormap.from_list("div", DIV)
im = ax.imshow(cm.values, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        v = cm.values[i, j]
        if i != j and abs(v) >= 0.3:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.6 else C["ink"])
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
fig.colorbar(im, ax=ax, shrink=0.7, label="Pearson r")
ax.set_title("Fig 22.3  Station-level correlation matrix (|r| ≥ 0.30 labelled)")
save(fig, FIG, "t22_fig03_correlation.png")

# =============================================================================
# 10. HYPOTHESIS TESTS
# =============================================================================
header("10. HYPOTHESIS TESTING")
valid = calls[calls.response_arrival_min.notna()].merge(
    st[["station_id", "area_type", "city", "streetlight_coverage_pct"]],
    left_on="ps_code", right_on="station_id")
vn = valid[valid.band == "Night"]

sub("H1  One-way ANOVA: night arrival time by area type")
groups = [g.response_arrival_min.values for _, g in vn.groupby("area_type")]
F, pF = stats.f_oneway(*groups)
lev = stats.levene(*groups)
kw = stats.kruskal(*groups)
ss_between = sum(len(g) * (g.mean() - vn.response_arrival_min.mean()) ** 2 for g in groups)
ss_total = ((vn.response_arrival_min - vn.response_arrival_min.mean()) ** 2).sum()
print(vn.groupby("area_type").response_arrival_min.agg(["count", "mean", "median", "std"]).round(2).to_string())
print(f"F = {F:.2f}, p = {pF:.2e}, eta-squared = {ss_between / ss_total:.3f}")
print(f"Levene (equal variances) p = {lev.pvalue:.2e} -> variances differ, so the")
print(f"rank-based Kruskal-Wallis is checked too: H = {kw.statistic:.1f}, p = {kw.pvalue:.2e}")
tk = stats.tukey_hsd(*groups)
names = sorted(vn.area_type.unique())
print("Tukey HSD pairs with p < 0.05:")
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        if tk.pvalue[i, j] < 0.05:
            print(f"   {names[i]:<12} vs {names[j]:<12} diff = "
                  f"{groups[i].mean() - groups[j].mean():+.2f} min  p = {tk.pvalue[i, j]:.3g}")
print("Decision: reject H0 -- mean night arrival time is not the same across area types.")

sub("H2  Chi-square: SLA breach x time band")
ct2 = pd.crosstab(valid.band, valid.breach.map({0.0: "Within 15 min", 1.0: "Breach"}))
chi2, p2, _, _ = stats.chi2_contingency(ct2)
print(ct2.to_string())
rates = valid.groupby("band").breach.mean() * 100
print(f"Breach rate: Night {rates['Night']:.1f}%  vs  Day {rates['Day']:.1f}%")
print(f"chi2 = {chi2:.1f}, p = {p2:.2e} -> reject H0 (breach depends on time band).")

sub("H3  Pearson: officers per lakh (night) vs P90 night arrival")
r3, p3 = stats.pearsonr(st.officers_per_lakh_night, st.night_p90_arrival)
rs3, ps3 = stats.spearmanr(st.officers_per_lakh_night, st.night_p90_arrival)
print(f"Pearson r = {r3:+.3f} (p = {p3:.2e}); Spearman rho = {rs3:+.3f} (p = {ps3:.2e})")
r3b, p3b = stats.pearsonr(st.pcr_per_10km2, st.night_p90_arrival)
print(f"For comparison, PCR vans per 10 km2 vs P90 arrival: r = {r3b:+.3f} (p = {p3b:.2e})")
print("Decision: H3 is NOT supported at the 5% level (weak, non-significant r).")
print("Reading: head-count per lakh people matters less than vehicles per unit\n"
      "area -- night response is a distance problem more than a staffing one.")

sub("H4  Chi-square: crimes against women share, low vs high streetlight")
med_light = st.streetlight_coverage_pct.median()
vn = vn.assign(light_grp=np.where(vn.streetlight_coverage_pct < med_light,
                                  "Below median light", "Above median light"),
               caw=np.where(vn.event_category == "Crime against women", "CAW", "Other"))
ct4 = pd.crosstab(vn.light_grp, vn.caw)
chi4, p4, _, _ = stats.chi2_contingency(ct4)
share = (ct4["CAW"] / ct4.sum(axis=1) * 100).round(2)
print(ct4.to_string())
print(f"CAW share: {share.to_dict()}")
print(f"chi2 = {chi4:.2f}, p = {p4:.2e}")
odds = (ct4.loc["Below median light", "CAW"] / ct4.loc["Below median light", "Other"]) / \
       (ct4.loc["Above median light", "CAW"] / ct4.loc["Above median light", "Other"])
print(f"Odds ratio (dark vs lit) = {odds:.2f} -> reject H0; the effect is real but modest.")

# =============================================================================
# 11. LEAKAGE-FREE MODELLING PIPELINE
# =============================================================================
header("11. LEAKAGE-FREE PIPELINE: will this night call breach 15 minutes?")
# use the station master BEFORE imputation so the pipeline does it itself
raw_st = stations_raw.copy()
raw_st.loc[raw_st.area_km2 > 150, "area_km2"] /= 100
raw_st.loc[raw_st.streetlight_coverage_pct > 100, "streetlight_coverage_pct"] = np.nan
mdl = calls[(calls.band == "Night") & calls.breach.notna()].merge(
    raw_st, left_on="ps_code", right_on="station_id")
num = ["hour", "month", "area_km2", "night_pop_k", "nightlife_index", "slum_pct",
       "streetlight_coverage_pct", "actual_strength", "night_shift_officers",
       "women_officers_night", "night_pcr_vehicles", "cctv_cameras"]
cat = ["city", "area_type", "event_category", "pink_patrol"]
Xm, ym = mdl[num + cat + ["station_id"]], mdl.breach.astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(Xm, ym, test_size=0.2, stratify=ym,
                                          random_state=ROLL_NO % 1000)
print(f"Rows: train {len(X_tr):,} / test {len(X_te):,}; breach prevalence {ym.mean():.3f}")

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("scale", RobustScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ("ps", TargetEncoder(random_state=1), ["station_id"]),   # cross-fitted inside
])
models = {
    "Logistic regression": LogisticRegression(max_iter=2000, C=0.5),
    "Hist. gradient boosting": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06,
                                                              max_leaf_nodes=24,
                                                              random_state=1),
}
cv = StratifiedKFold(5, shuffle=True, random_state=ROLL_NO % 1000)
res = []
for name, m in models.items():
    pipe = Pipeline([("prep", pre), ("model", m)])
    cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
    pipe.fit(X_tr, y_tr)
    test_auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
    res.append((name, "clean pipeline", cv_auc.mean(), cv_auc.std(), test_auc))

# the WRONG way, for contrast: station breach rate computed on ALL rows (incl. test)
leak = Xm.copy()
leak["ps_breach_rate"] = mdl.groupby("station_id").breach.transform("mean")
Xl = leak[num + ["ps_breach_rate"]].fillna(leak[num].median())
Xl = StandardScaler().fit_transform(Xl)                 # scaler also sees test rows
Xl_tr, Xl_te, yl_tr, yl_te = train_test_split(Xl, ym, test_size=0.2, stratify=ym,
                                              random_state=ROLL_NO % 1000)
lr = LogisticRegression(max_iter=2000).fit(Xl_tr, yl_tr)
cv_l = cross_val_score(LogisticRegression(max_iter=2000), Xl_tr, yl_tr, cv=cv, scoring="roc_auc")
res.append(("Logistic regression", "LEAKY (target rate on all rows)", cv_l.mean(), cv_l.std(),
            roc_auc_score(yl_te, lr.predict_proba(Xl_te)[:, 1])))
res_df = pd.DataFrame(res, columns=["model", "setup", "cv_auc_mean", "cv_auc_sd", "test_auc"])
print(res_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("The leaky version looks better only because each station's breach rate was\n"
      "computed with the very rows it is later tested on. Inside the clean pipeline,\n"
      "imputation, scaling and target-encoding are re-fitted on each training fold.")

# =============================================================================
# 12. DATA REDUCTION
# =============================================================================
header("12. DATA REDUCTION")
sub("12a  PCA on 10 standardised station features")
pca_cols = ["night_pop_k", "area_km2", "nightlife_index", "slum_pct",
            "streetlight_coverage_pct", "officers_per_lakh_night", "pcr_per_10km2",
            "night_calls_per_lakh", "night_p90_arrival", "caw_share_night"]
Zp = StandardScaler().fit_transform(st[pca_cols])
pca = PCA().fit(Zp)
evr = pca.explained_variance_ratio_
k90 = int(np.argmax(np.cumsum(evr) >= 0.90) + 1)
print("Explained variance:", " ".join(f"PC{i + 1}={v:.3f}" for i, v in enumerate(evr)))
print(f"Components needed for 90% variance: {k90} of {len(pca_cols)}")
load = pd.DataFrame(pca.components_[:3].T, index=pca_cols, columns=["PC1", "PC2", "PC3"])
print(load.round(2).to_string())
scores = pca.transform(Zp)
st["PC1"], st["PC2"] = scores[:, 0], scores[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.3]})
ax = axes[0]
ax.bar(range(1, len(evr) + 1), evr * 100, color=C["blue"], width=0.6)
ax.plot(range(1, len(evr) + 1), np.cumsum(evr) * 100, color=C["ink"], lw=1.5, marker="o", ms=4)
ax.axhline(90, color=C["grey"], ls="--", lw=0.8)
ax.text(len(evr), 91.5, "90%", ha="right", fontsize=8, color=C["ink2"])
ax.set_xlabel("Principal component"); ax.set_ylabel("% variance explained")
ax.set_title("Fig 22.4a  Scree plot"); ax.set_xticks(range(1, len(evr) + 1))
ax = axes[1]
for i, at in enumerate(sorted(st.area_type.unique())):
    d = st[st.area_type == at]
    ax.scatter(d.PC1, d.PC2, s=22, color=CAT[i], label=at, edgecolor="white", lw=0.5)
short = {"night_pop_k": "night pop.", "streetlight_coverage_pct": "streetlight",
         "officers_per_lakh_night": "officers/lakh", "night_calls_per_lakh": "calls/lakh",
         "area_km2": "area", "slum_pct": "slum %", "pcr_per_10km2": "PCR/area",
         "night_p90_arrival": "P90 arrival", "caw_share_night": "CAW share",
         "nightlife_index": "nightlife"}
mag = np.hypot(*pca.components_[:2])
placed = []
for c, (a, b), m_ in zip(pca_cols, pca.components_[:2].T, mag):
    if m_ >= np.sort(mag)[-5]:                      # five longest arrows only
        ax.annotate("", xy=(a * 4, b * 4), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=C["ink"], lw=0.9))
        tx, ty = a * 4.4, b * 4.4
        while any(abs(tx - px) < 1.2 and abs(ty - py) < 0.3 for px, py in placed):
            ty -= 0.32                                  # nudge labels that collide
        placed.append((tx, ty))
        ax.text(tx, ty, short[c], fontsize=7, color=C["ink"], ha="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
ax.set_xlabel(f"PC1 ({evr[0] * 100:.0f}%)"); ax.set_ylabel(f"PC2 ({evr[1] * 100:.0f}%)")
ax.legend(fontsize=7, loc="lower left", ncol=2)
ax.set_title("Fig 22.4b  Stations on the first two components")
save(fig, FIG, "t22_fig04_pca.png")

sub("12b  Haar wavelet compression of the hourly call series")
calls["hour_stamp"] = calls.ts.dt.floor("h")
series = calls.groupby("hour_stamp").size().reindex(
    pd.date_range("2025-01-01", periods=24 * 365, freq="h", tz="Asia/Kolkata"), fill_value=0)
sig = series.values[:8192].astype(float)                 # power of two for Haar
coeffs = pywt.wavedec(sig, "haar", level=8)
flat = np.concatenate([c.ravel() for c in coeffs])
for keep in [0.02, 0.05, 0.10]:
    thr = np.quantile(np.abs(flat), 1 - keep)
    kept = [pywt.threshold(c, thr, mode="hard") for c in coeffs]
    rec = pywt.waverec(kept, "haar")[: len(sig)]
    err = np.sqrt(np.mean((rec - sig) ** 2))
    r_rec = np.corrcoef(rec, sig)[0, 1]
    print(f"  keep {keep * 100:4.0f}% of coefficients -> compression {1 / keep:4.0f}:1, "
          f"RMSE {err:.2f} calls/h, r(original, rebuilt) = {r_rec:.3f}")
    if keep == 0.05:
        rec05 = rec
fig, ax = plt.subplots(figsize=(10, 3))
w = slice(24 * 7 * 6, 24 * 7 * 8)                       # two weeks in February
ax.plot(series.index[:8192][w], sig[w], color=C["grey"], lw=0.8, label="Raw hourly calls")
ax.plot(series.index[:8192][w], rec05[w], color=C["blue"], lw=1.8,
        label="Rebuilt from 5% of Haar coefficients")
ax.set_ylabel("Calls per hour"); ax.legend(loc="upper left", ncol=2)
ax.set_title("Fig 22.5  Haar wavelet reduction keeps the nightly peaks and drops the noise")
save(fig, FIG, "t22_fig05_haar_wavelet.png")

sub("12c  Parametric numerosity reduction: log-linear regression")
Xr = pd.DataFrame({"log_night_pop": np.log(st.night_pop_k), "nightlife": st.nightlife_index,
                   "slum_pct": st.slum_pct, "streetlight": st.streetlight_coverage_pct})
yr = np.log(st.night_calls)
reg = LinearRegression().fit(Xr, yr)
pred = np.exp(reg.predict(Xr))
print(f"log(night_calls) = {reg.intercept_:.3f} + " +
      " + ".join(f"{c:.4f}*{n}" for c, n in zip(reg.coef_, Xr.columns)))
print(f"R-squared = {reg.score(Xr, yr):.3f}; MAPE = "
      f"{np.mean(np.abs(pred - st.night_calls) / st.night_calls) * 100:.1f}%")
print(f"150 station counts are now summarised by 5 parameters.")

sub("12d  Clustering (k-Means) as numerosity reduction")
k_cols = ["night_calls_per_lakh", "night_p90_arrival", "night_breach_rate",
          "caw_share_night", "officers_per_lakh_night", "streetlight_coverage_pct",
          "pcr_per_10km2"]
Zk = StandardScaler().fit_transform(st[k_cols])
sil = {}
for k in range(2, 7):
    km = KMeans(k, n_init=20, random_state=ROLL_NO % 1000).fit(Zk)
    sil[k] = silhouette_score(Zk, km.labels_)
print("Silhouette by k:", {k: round(v, 3) for k, v in sil.items()})
k_best = max(sil, key=sil.get)
k_use = 3 if sil.get(3, 0) >= sil[k_best] - 0.03 else k_best
km = KMeans(k_use, n_init=20, random_state=ROLL_NO % 1000).fit(Zk)
st["cluster"] = km.labels_
prof = st.groupby("cluster")[k_cols].mean()
prof["stations"] = st.cluster.value_counts().sort_index()
print(f"Using k = {k_use}; {len(st)} stations reduced to {k_use} centroids:")
print(prof.round(2).to_string())

sub("12e  Stratified vs simple random sampling (10% of night calls)")
nc = calls[calls.band == "Night"].copy()
nc["stratum"] = nc.ps_code.str[3:6] + "|" + nc.event_category
truth = nc.stratum.value_counts(normalize=True)
_, strat = train_test_split(nc, test_size=0.10, stratify=nc.stratum,
                            random_state=ROLL_NO % 1000)
err_s = (strat.stratum.value_counts(normalize=True) - truth).abs().max()
err_r = np.mean([(nc.sample(frac=0.10, random_state=s).stratum.value_counts(normalize=True)
                  .reindex(truth.index, fill_value=0) - truth).abs().max() for s in range(30)])
print(f"Strata = city x category = {nc.stratum.nunique()}")
print(f"Largest stratum-share error: stratified {err_s * 100:.3f} pts | "
      f"simple random (avg of 30) {err_r * 100:.3f} pts")

# =============================================================================
# 13. TRANSFORMATION -- robust normalisation + supervised discretisation
# =============================================================================
header("13. TRANSFORMATION")
sub("13a  Outlier-robust normalisation of night calls per lakh")
v = st[["night_calls_per_lakh"]]
tr = pd.DataFrame({
    "raw": v.night_calls_per_lakh,
    "min-max": MinMaxScaler().fit_transform(v).ravel(),
    "z-score": StandardScaler().fit_transform(v).ravel(),
    "robust (median/IQR)": RobustScaler().fit_transform(v).ravel()})
print(tr.describe().T[["mean", "50%", "min", "max", "std"]].round(3).to_string())
mid = tr["min-max"].between(tr["min-max"].quantile(0.25), tr["min-max"].quantile(0.75))
print(f"Middle 50% of stations squeezed into a min-max width of "
      f"{tr.loc[mid, 'min-max'].max() - tr.loc[mid, 'min-max'].min():.3f}; "
      f"robust scaling gives them width "
      f"{tr.loc[mid, 'robust (median/IQR)'].max() - tr.loc[mid, 'robust (median/IQR)'].min():.3f}.")

sub("13b  Supervised (entropy-based) discretisation of PCR vans per 10 km2")
st["high_breach"] = (st.night_breach_rate > st.night_breach_rate.median()).astype(int)
dt = DecisionTreeClassifier(criterion="entropy", max_leaf_nodes=4, min_samples_leaf=15,
                            random_state=0).fit(st[["pcr_per_10km2"]], st.high_breach)
cuts = sorted(t for t in dt.tree_.threshold if t > -2)
print(f"Entropy cut points: {[round(float(c), 2) for c in cuts]}")
edges = [-np.inf] + cuts + [np.inf]
st["pcr_band"] = pd.cut(st.pcr_per_10km2, edges)
sup = st.groupby("pcr_band", observed=True).agg(stations=("station_id", "size"),
                                                high_breach_share=("high_breach", "mean"),
                                                mean_breach=("night_breach_rate", "mean"))
print(sup.round(3).to_string())
eq = st.groupby(pd.cut(st.pcr_per_10km2, len(cuts) + 1), observed=True).high_breach.mean()
print("Equal-width bins for comparison (share of high-breach stations):")
print(eq.round(3).to_string())

# =============================================================================
# 14. OLAP DATA CUBE
# =============================================================================
header("14. OLAP DATA CUBE (night calls)")
cube_src = calls[calls.band == "Night"].merge(st[["station_id", "area_type", "zone"]],
                                              left_on="ps_code", right_on="station_id")
cube_src["city"] = cube_src.ps_code.str[3:6]
cube_src["hour_band"] = pd.cut(cube_src.hour.replace({22: -2, 23: -1}), [-3, -1, 1, 3, 6],
                               labels=["22-24", "00-02", "02-04", "04-06"])
cube = cube_src.groupby(["city", "zone", "area_type", "quarter", "hour_band",
                         "event_category"], observed=True).agg(
    calls=("call_id", "size"), breach=("breach", "mean"),
    med_arrival=("response_arrival_min", "median")).reset_index()
print(f"Base cuboid: {len(cube):,} cells (6 dimensions, 3 measures)")
sub("Roll-up: city -> all cities (calls, breach %)")
ru = cube_src.groupby("city").agg(calls=("call_id", "size"), breach_pct=("breach", "mean"))
ru["breach_pct"] *= 100
print(ru.sort_values("breach_pct", ascending=False).round(1).to_string())
print(f"ALL cities: calls = {len(cube_src):,}, breach = {cube_src.breach.mean() * 100:.1f}%")
sub("Drill-down: DEL -> zone -> hour band (breach %)")
dd = cube_src[cube_src.city == "DEL"].pivot_table(index="zone", columns="hour_band",
                                                  values="breach", aggfunc="mean", observed=True) * 100
print(dd.round(1).to_string())
sub("Slice: event_category = 'Crime against women' (median arrival by city)")
sl_ = cube_src[cube_src.event_category == "Crime against women"].groupby("city") \
    .response_arrival_min.median().sort_values()
print(sl_.round(1).to_string())
sub("Dice: cities {DEL, MUM, BLR} x area {Residential, Peri-urban} x Q4")
dc = cube_src[cube_src.city.isin(["DEL", "MUM", "BLR"]) &
              cube_src.area_type.isin(["Residential", "Peri-urban"]) &
              (cube_src.quarter == "Q4")]
print(dc.groupby(["city", "area_type"]).agg(calls=("call_id", "size"),
                                            breach_pct=("breach", "mean"))
      .assign(breach_pct=lambda d: d.breach_pct * 100).round(1).to_string())
sub("Pivot: area type x hour band (breach %)")
pv = cube_src.pivot_table(index="area_type", columns="hour_band", values="breach",
                          aggfunc="mean", observed=True) * 100
print(pv.round(1).to_string())
cube.to_csv(os.path.join(PROC, "t22_olap_cube.csv"), index=False)

fig, ax = plt.subplots(figsize=(6.2, 3.4))
cmap_seq = LinearSegmentedColormap.from_list("seq", SEQ)
im = ax.imshow(pv.values, cmap=cmap_seq, aspect="auto")
ax.set_xticks(range(pv.shape[1])); ax.set_xticklabels(pv.columns)
ax.set_yticks(range(pv.shape[0])); ax.set_yticklabels(pv.index)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        val = pv.values[i, j]
        ax.text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=8,
                color="white" if val > pv.values.mean() else C["ink"])
ax.grid(False); ax.set_xlabel("Night hour band")
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Fig 22.6  OLAP pivot: share of calls missing the 15-min target")
save(fig, FIG, "t22_fig06_olap_pivot.png")

# =============================================================================
# 15. DISTRIBUTION & STRATIFICATION CHARTS
# =============================================================================
header("15. DISTRIBUTION CHARTS")
va = calls[calls.response_arrival_min.notna()]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
ax = axes[0]
bins_ = np.arange(0, 60, 1.5)
for b, col in [("Day", DAY_C), ("Night", NIGHT_C)]:
    ax.hist(va[va.band == b].response_arrival_min, bins=bins_, density=True, alpha=0.55,
            color=col, label=b)
ax.axvline(SLA_MIN, color=C["ink"], ls="--", lw=0.9)
ax.text(SLA_MIN + 0.6, ax.get_ylim()[1] * 0.92, "15-min target", fontsize=8)
ax.set_xlabel("Arrival time (min)"); ax.set_ylabel("Density"); ax.legend()
ax.set_title("Fig 22.7a  Histogram")
ax = axes[1]
for b, col in [("Day", DAY_C), ("Night", NIGHT_C)]:
    xs = np.sort(va[va.band == b].response_arrival_min.values)
    ax.step(xs, np.arange(1, len(xs) + 1) / len(xs), color=col, lw=1.8, label=b)
    at15 = np.searchsorted(xs, SLA_MIN) / len(xs)
    if b == "Night":
        ax.text(SLA_MIN - 0.8, at15 + 0.05, f"Night: {at15 * 100:.0f}% within 15 min",
                fontsize=7.5, color=C["ink"], ha="right")
    else:
        ax.text(SLA_MIN + 0.8, at15 - 0.08, f"Day: {at15 * 100:.0f}% within 15 min",
                fontsize=7.5, color=C["ink"])
ax.axvline(SLA_MIN, color=C["ink"], ls="--", lw=0.9)
ax.set_xlim(0, 45); ax.set_xlabel("Arrival time (min)"); ax.set_ylabel("Share of calls answered")
ax.legend(loc="lower right")
ax.set_title("Fig 22.7b  ECDF")
save(fig, FIG, "t22_fig07_hist_ecdf.png")

order = vn.groupby("area_type").response_arrival_min.median().sort_values().index.tolist()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
data = [vn[vn.area_type == a].response_arrival_min.values for a in order]
bp = axes[0].boxplot(data, tick_labels=order, patch_artist=True, widths=0.5,
                     flierprops=dict(marker=".", ms=2, color=C["grey"], alpha=0.4),
                     medianprops=dict(color=C["ink"], lw=1.4))
for patch in bp["boxes"]:
    patch.set_facecolor("#cce3fd"); patch.set_edgecolor(C["blue"])
axes[0].set_title("Fig 22.8a  Box plot: night arrival by area type")
axes[0].set_ylabel("Night arrival time (min)")
vp = axes[1].violinplot(data, showmedians=True, widths=0.75)
for b in vp["bodies"]:
    b.set_facecolor(C["blue"]); b.set_alpha(0.35); b.set_edgecolor(C["blue"])
for k in ("cbars", "cmins", "cmaxes", "cmedians"):
    vp[k].set_color(C["ink"]); vp[k].set_linewidth(0.8)
axes[1].set_xticks(range(1, len(order) + 1)); axes[1].set_xticklabels(order)
axes[1].set_title("Fig 22.8b  Violin plot: same data, full shape")
for ax in axes:
    ax.axhline(SLA_MIN, color=C["red"], ls="--", lw=0.8)
    ax.tick_params(axis="x", labelsize=7.5)
axes[0].set_ylim(0, 60)
save(fig, FIG, "t22_fig08_box_violin.png")

# =============================================================================
# 16. RISK-BASED NIGHT POLICING FRAMEWORK
# =============================================================================
header("16. NIGHT RISK INDEX (NRI) AND DEPLOYMENT GAP")
def rz(s):                                   # robust z: (x - median) / IQR
    return (s - s.median()) / (s.quantile(0.75) - s.quantile(0.25))


comp = pd.DataFrame({
    # log first: CBDs empty out at night, so their per-lakh rates explode
    "Incidence": rz(np.log(st.night_calls_per_lakh)),
    "Vulnerability": (rz(st.caw_share_night) + rz(st.slum_pct)
                      + rz(-st.streetlight_coverage_pct) + rz(st.felt_unsafe_after_10pm_pct.fillna(
                          st.felt_unsafe_after_10pm_pct.median()))) / 4,
    "Response gap": (rz(st.night_p90_arrival) + rz(st.night_breach_rate)) / 2,
    # workload per officer and van coverage per area (not per head of population)
    "Deployment deficit": (rz(st.night_calls / st.night_shift_officers) + rz(-st.pcr_per_10km2)) / 2,
})
W = {"Incidence": 0.30, "Vulnerability": 0.25, "Response gap": 0.25, "Deployment deficit": 0.20}
raw_nri = sum(comp[k] * w for k, w in W.items())
st["NRI"] = (raw_nri.rank(pct=True) * 100).round(1)
st["tier"] = pd.cut(st.NRI, [0, 50, 80, 100], labels=["Tier 3 - Routine",
                                                       "Tier 2 - Watch",
                                                       "Tier 1 - Priority"])
print("Weights:", W)
# sensitivity: move each weight by +/-0.05 (re-normalised) and compare Tier 1 lists
base_t1 = set(st.station_id[st.NRI > 80])
overlaps = []
for k_ in W:
    for d_ in (-0.05, 0.05):
        w2 = dict(W); w2[k_] += d_
        tot_ = sum(w2.values())
        alt = sum(comp[c_] * w_ / tot_ for c_, w_ in w2.items()).rank(pct=True) * 100
        alt_t1 = set(st.station_id[alt > 80])
        overlaps.append(len(base_t1 & alt_t1) / len(base_t1))
print(f"Sensitivity (each weight +/-0.05): Tier 1 overlap with base list "
      f"min {min(overlaps) * 100:.0f}%, mean {np.mean(overlaps) * 100:.0f}% over {len(overlaps)} variants")
print(st.tier.value_counts().sort_index().to_string())

# reallocate the SAME night head-count inside each city, in proportion to
# a 50:50 mix of night population and night calls, weighted by risk
# (budget-neutral redeployment)
share_pop = st.night_pop_k / st.groupby("city").night_pop_k.transform("sum")
share_calls = st.night_calls / st.groupby("city").night_calls.transform("sum")
st["demand"] = (0.5 * share_pop + 0.5 * share_calls) * (0.5 + st.NRI / 100)
st["officers_needed"] = st.groupby("city").night_shift_officers.transform("sum") * \
    st.demand / st.groupby("city").demand.transform("sum")
st["officer_gap"] = (st.officers_needed - st.night_shift_officers).round(0)
top = st.sort_values("NRI", ascending=False).head(10)[
    ["station_id", "city", "area_type", "NRI", "night_calls_per_lakh", "night_p90_arrival",
     "night_breach_rate", "officers_per_lakh_night", "officer_gap"]]
print("\nTop-10 priority stations:")
print(top.round(2).to_string(index=False))
tier_tbl = st.groupby("tier", observed=True).agg(
    stations=("station_id", "size"), night_calls_per_lakh=("night_calls_per_lakh", "mean"),
    p90_arrival=("night_p90_arrival", "mean"), breach=("night_breach_rate", "mean"),
    officers_per_lakh=("officers_per_lakh_night", "mean"), net_gap=("officer_gap", "sum"))
print("\nTier summary:")
print(tier_tbl.round(2).to_string())
moved = st.officer_gap.clip(lower=0).sum()
print(f"\nBudget-neutral redeployment moves about {moved:.0f} of "
      f"{st.night_shift_officers.sum():,} night officers ({moved / st.night_shift_officers.sum() * 100:.1f}%).")

fig, ax = plt.subplots(figsize=(7.5, 4.2))
tier_col = {"Tier 3 - Routine": C["grey"], "Tier 2 - Watch": C["yellow"], "Tier 1 - Priority": C["red"]}
for t, col in tier_col.items():
    d = st[st.tier == t]
    ax.scatter(d.officers_per_lakh_night, d.night_calls_per_lakh, s=d.night_p90_arrival * 2,
               color=col, alpha=0.8, edgecolor="white", lw=0.6, label=t)
ax.axvline(st.officers_per_lakh_night.median(), color=C["rule"], lw=1)
ax.axhline(st.night_calls_per_lakh.median(), color=C["rule"], lw=1)
ax.text(st.officers_per_lakh_night.max(), st.night_calls_per_lakh.max(),
        "many calls,\nmany officers", ha="right", va="top", fontsize=7.5, color=C["ink2"])
ax.text(st.officers_per_lakh_night.min(), st.night_calls_per_lakh.max(),
        "many calls,\nfew officers", ha="left", va="top", fontsize=7.5, color=C["ink2"])
ax.set_xlabel("Night officers per lakh night population")
ax.set_ylabel("Night calls per lakh (2025)")
ax.legend(loc="lower right", title="Bubble size = P90 arrival", title_fontsize=7)
ax.set_title("Fig 22.9  Night Risk Index tiers against deployment")
save(fig, FIG, "t22_fig09_risk_tiers.png")

# =============================================================================
# 17. EXECUTIVE DASHBOARD
# =============================================================================
header("17. EXECUTIVE DASHBOARD")
fig = plt.figure(figsize=(14, 8.6))
gs = gridspec.GridSpec(2, 3, top=0.76, bottom=0.06, hspace=0.45, wspace=0.32)
fig.text(0.06, 0.965, "Night-time policing, 10 Indian cities, 2025: where the gaps are",
         fontsize=15, fontweight="bold", color=C["ink"])
fig.text(0.06, 0.94, "Synthetic ERSS-112 log, 150 stations, seed 12413003.  "
         "Night = 22:00-05:59.  Target = police on scene within 15 minutes.",
         fontsize=9, color=C["ink2"])
kpis = [(f"{(calls.band == 'Night').sum():,}", "night calls logged"),
        (f"{va[va.band == 'Night'].response_arrival_min.median():.1f} min",
         f"median night arrival (day {va[va.band == 'Day'].response_arrival_min.median():.1f})"),
        (f"{rates['Night']:.0f}%", f"night calls over 15 min (day {rates['Day']:.0f}%)"),
        (f"{(st.tier == 'Tier 1 - Priority').sum()}", "stations in Tier 1 priority")]
for i, (big, small) in enumerate(kpis):
    ax = fig.add_axes([0.06 + i * 0.225, 0.82, 0.2, 0.08]); ax.axis("off")
    ax.text(0, 0.55, big, fontsize=22, fontweight="bold", color=C["ink"])
    ax.text(0, 0.12, small, fontsize=9, color=C["ink2"])

ax = fig.add_subplot(gs[0, 0:2])
hr = calls.groupby(["hour", "band"]).size().unstack(fill_value=0).sum(axis=1)
cols_ = [NIGHT_C if h in NIGHT_HOURS else DAY_C for h in hr.index]
ax.bar(hr.index, hr.values, color=cols_, width=0.75)
ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("Hour of day")
ax.set_ylabel("Calls (2025)")
ax.set_title("A. Call load by hour: the night shift carries the evening peak")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=NIGHT_C, label="Night (22:00-05:59)"),
                   Patch(color=DAY_C, label="Day")], loc="upper center", ncol=2)
ax.set_ylim(0, hr.max() * 1.15)

ax = fig.add_subplot(gs[0, 2])
bt = valid.groupby(["area_type", "band"]).breach.mean().unstack() * 100
bt = bt.sort_values("Night")
y = np.arange(len(bt))
ax.hlines(y, bt.Day, bt.Night, color=C["rule"], lw=2)
ax.scatter(bt.Day, y, color=DAY_C, s=40, zorder=3, label="Day")
ax.scatter(bt.Night, y, color=NIGHT_C, s=40, zorder=3, label="Night")
ax.set_yticks(y); ax.set_yticklabels(bt.index, fontsize=8)
ax.set_xlabel("% calls over 15 min"); ax.legend(loc="lower right")
ax.grid(axis="x", color="#ececec"); ax.grid(axis="y", visible=False)
ax.set_title("B. Breach rate, day vs night")

ax = fig.add_subplot(gs[1, 0])
cp = st.groupby("city").night_p90_arrival.mean().sort_values()
ax.barh(cp.index, cp.values, color=[C["red"] if v == cp.max() else C["blue"] for v in cp.values],
        height=0.6)
for i, v_ in enumerate(cp.values):
    ax.text(v_ + 0.3, i, f"{v_:.1f}", va="center", fontsize=7.5)
ax.set_xlabel("Mean station P90 night arrival (min)")
ax.grid(axis="x", color="#ececec"); ax.grid(axis="y", visible=False)
ax.set_title("C. Slowest 10% of night responses")

ax = fig.add_subplot(gs[1, 1])
for t, col in tier_col.items():
    d = st[st.tier == t]
    ax.scatter(d.pcr_per_10km2, d.night_p90_arrival, s=18, color=col, label=t.split(" - ")[1],
               edgecolor="white", lw=0.4)
ax.set_xlabel("PCR vans per 10 km²"); ax.set_ylabel("P90 night arrival (min)")
ax.legend(fontsize=7, loc="upper right")
ax.set_title(f"D. Vehicles, not head-count (r = {r3b:.2f})")

ax = fig.add_subplot(gs[1, 2])
im = ax.imshow(pv.values, cmap=cmap_seq, aspect="auto")
ax.set_xticks(range(pv.shape[1])); ax.set_xticklabels(pv.columns, fontsize=7.5)
ax.set_yticks(range(pv.shape[0])); ax.set_yticklabels(pv.index, fontsize=7.5)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        ax.text(j, i, f"{pv.values[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                color="white" if pv.values[i, j] > pv.values.mean() else C["ink"])
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("E. Breach % by area and hour band")
save(fig, FIG, "t22_fig10_executive_dashboard.png")

# =============================================================================
# 18. SAVE PROCESSED TABLES
# =============================================================================
header("18. OUTPUT FILES")
st.drop(columns=["key"]).to_csv(os.path.join(PROC, "t22_stations_integrated.csv"), index=False)
calls.drop(columns=["hour_stamp"]).to_csv(os.path.join(PROC, "t22_calls_clean.csv"), index=False)
veracity.to_csv(os.path.join(PROC, "t22_veracity_audit.csv"), index=False)
for f_ in sorted(os.listdir(PROC)):
    if f_.startswith("t22"):
        print("  ", f_)
print("\nDone.")
