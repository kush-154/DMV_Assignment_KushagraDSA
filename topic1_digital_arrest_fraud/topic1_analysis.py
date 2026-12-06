"""
TOPIC 1 (Theme I - New Age Policing, AI & Cyber Security; Topic No. 2)
Combating Digital Arrest Frauds in India - end-to-end data analytics study
Author : Kushagra Agrawal | Roll No. 12413032 | Data Science & Analytics, IIIT Sonepat

Run:  python topic1_analysis.py      (from inside this folder; writes data/, figures/, outputs/)
Data: SYNTHETIC, seeded with np.random.seed(12413032); structure inspired by I4C / NCRP
      complaint fields. No real victim data is used.
"""
import os, sys, json, difflib, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from common import *

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
D, F, O = (os.path.join(HERE, p) for p in ("data", "figures", "outputs"))
np.random.seed(ROLL_NO); rng = np.random.default_rng(ROLL_NO)
tufte_style()
pd.set_option("display.width", 140, "display.max_columns", 30)

# ======================================================================================
# 0. PROBLEM FORMULATION & HYPOTHESES  (Analytics Lifecycle)
# ======================================================================================
h("0. PROBLEM FORMULATION")
print("""Problem : 'Digital arrest' frauds - victims are kept on video call by fake CBI/ED/Customs/
          police officers and coerced to transfer money. Police need to know WHO is targeted,
          HOW MUCH is lost, and WHETHER fast reporting lets banks freeze funds.
Universe: all digital-arrest complaints on the national cybercrime portal, 2024-2025.
Sample  : 3,200 synthetic complaints (2,600 portal-CSV rows + 800 state-cyber-cell JSON rows, 200 overlap).
H1: Mean log-loss differs across impersonated agencies (one-way ANOVA).
H2: Earlier reporting (hours_to_report) -> higher fraction of money frozen (Pearson / ANOVA over bands).
H3: Older victims lose more (Pearson r between age and log-loss).
H4: Impersonated agency is NOT independent of contact channel (Chi-square).""")

# ======================================================================================
# 1. SYNTHETIC DATA GENERATION (two sources: portal CSV + state cyber-cell JSON)
# ======================================================================================
STATES = {  # state: (zone, weight, districts)
 "Maharashtra": ("West", 12, ["Mumbai", "Pune", "Nagpur"]),
 "Delhi": ("North", 11, ["New Delhi", "South West Delhi", "North Delhi"]),
 "Karnataka": ("South", 10, ["Bengaluru Urban", "Mysuru", "Mangaluru"]),
 "Uttar Pradesh": ("North", 10, ["Gautam Buddh Nagar", "Lucknow", "Ghaziabad"]),
 "Telangana": ("South", 8, ["Hyderabad", "Rangareddy", "Warangal"]),
 "Tamil Nadu": ("South", 7, ["Chennai", "Coimbatore", "Madurai"]),
 "Gujarat": ("West", 7, ["Ahmedabad", "Surat", "Vadodara"]),
 "West Bengal": ("East", 6, ["Kolkata", "Howrah", "Siliguri"]),
 "Haryana": ("North", 7, ["Gurugram", "Faridabad", "Sonipat"]),
 "Rajasthan": ("West", 4, ["Jaipur", "Jodhpur", "Udaipur"]),
 "Kerala": ("South", 4, ["Ernakulam", "Thiruvananthapuram", "Kozhikode"]),
 "Madhya Pradesh": ("Central", 4, ["Indore", "Bhopal", "Gwalior"]),
 "Punjab": ("North", 3, ["Ludhiana", "Amritsar", "Mohali"]),
 "Bihar": ("East", 3, ["Patna", "Gaya", "Muzaffarpur"]),
 "Odisha": ("East", 4, ["Bhubaneswar", "Cuttack", "Rourkela"]),
}
AGENCY = {"CBI": 0.35, "Customs/Narcotics": 0.20, "ED": 0.25, "Police/Cyber Cell": 0.15, "TRAI/Telecom": 0.05}
AGENCY_EFFECT = {"CBI": 0.45, "Customs/Narcotics": 0.15, "ED": 0.65, "Police/Cyber Cell": -0.15, "TRAI/Telecom": -0.45}
OCC = {"Retired": 0.20, "Salaried (Private)": 0.25, "Government Employee": 0.12, "Business Owner": 0.14,
       "Doctor/Professional": 0.07, "Homemaker": 0.10, "Student": 0.12}
OCC_EFFECT = {"Retired": 0.20, "Salaried (Private)": 0.0, "Government Employee": 0.05, "Business Owner": 0.40,
              "Doctor/Professional": 0.55, "Homemaker": -0.15, "Student": -0.55}
CHANNEL = ["WhatsApp Video", "Skype", "Phone Call", "Telegram"]
N = 3200

def make_master(n):
    st = rng.choice(list(STATES), n, p=np.array([v[1] for v in STATES.values()]) / sum(v[1] for v in STATES.values()))
    df = pd.DataFrame({"complaint_id": [f"NCRP-DA-{i:05d}" for i in range(1, n + 1)], "state": st})
    df["zone"] = df.state.map(lambda s: STATES[s][0])
    df["district"] = [rng.choice(STATES[s][2]) for s in st]
    # complaint volume grows through 2024-25 (digital-arrest wave): weight months with a rising trend
    months = pd.period_range("2024-01", "2025-12", freq="M"); w = np.linspace(1, 5, len(months)) ** 1.3
    mo = rng.choice(len(months), n, p=w / w.sum())
    df["date"] = [months[m].to_timestamp() + pd.Timedelta(days=int(rng.integers(0, 28))) for m in mo]
    df["victim_age"] = np.clip(rng.normal(53, 14, n), 20, 88).round().astype(float)
    df["victim_gender"] = rng.choice(["Male", "Female"], n, p=[0.64, 0.36])
    df["occupation"] = rng.choice(list(OCC), n, p=list(OCC.values()))
    df["agency"] = rng.choice(list(AGENCY), n, p=list(AGENCY.values()))
    ch_p = {"CBI": [.55, .20, .15, .10], "Customs/Narcotics": [.30, .15, .45, .10], "ED": [.50, .30, .10, .10],
            "Police/Cyber Cell": [.25, .10, .55, .10], "TRAI/Telecom": [.10, .05, .80, .05]}
    df["channel"] = [rng.choice(CHANNEL, p=ch_p[a]) for a in df.agency]
    # log-normal loss (heavy right tail), driven by age, agency and occupation
    mu = 12.0 + 0.012 * (df.victim_age - 50) + df.agency.map(AGENCY_EFFECT) + df.occupation.map(OCC_EFFECT) \
         + np.where(df.channel.isin(["WhatsApp Video", "Skype"]), 0.25, 0.0)
    df["amount_lost"] = np.exp(rng.normal(mu, 0.95)).round(-2)
    # reporting delay (hours): log-normal; younger & metro victims report faster
    mu_h = 3.3 + 0.012 * (df.victim_age - 50) - 0.25 * df.zone.isin(["North", "West"])
    df["hours_to_report"] = np.exp(rng.normal(mu_h, 1.1)).round(1)
    # 'golden hour' effect: recovery ratio decays with delay
    ratio = np.clip(0.62 * np.exp(-df.hours_to_report / 30) + rng.normal(0, 0.07, n), 0, 1)
    ratio[rng.random(n) < 0.12] = 0.0              # funds already layered through mule accounts
    df["amount_frozen"] = (df.amount_lost * ratio).round(-2)
    df["recovery_ratio"] = (df.amount_frozen / df.amount_lost).round(4)
    df["status"] = np.select([df.recovery_ratio >= 0.25, df.recovery_ratio > 0],
                             ["Funds Frozen", "FIR Registered"], "Complaint Only")
    return df

master = make_master(N)

# --- Source A: portal CSV (first 2,600 ids) with injected quality problems ---
A = master.iloc[:2600].copy()
A["date"] = A.date.dt.strftime("%Y-%m-%d")
for col, p in [("victim_age", .06), ("hours_to_report", .08), ("occupation", .04), ("channel", .03)]:
    A.loc[rng.random(len(A)) < p, col] = np.nan                       # missing values
big = rng.choice(A.index, 12, replace=False); A.loc[big, "amount_lost"] *= 40  # extreme outliers (keying errors)
bad = rng.choice(A.index, 6, replace=False); A.loc[bad, "hours_to_report"] = -A.loc[bad, "hours_to_report"].abs()  # invalid
A = pd.concat([A, A.sample(40, random_state=ROLL_NO)])                # 40 exact duplicate rows
A.to_csv(f"{D}/ncrp_complaints.csv", index=False)

# --- Source B: state cyber-cell JSON (ids 2401-3200; 200 overlap), different schema/units/spellings ---
Bm = master.iloc[2400:].copy()
spell = {"Maharashtra": ["MAHARASHTRA", "Maharastra", "MH"], "Delhi": ["NCT Delhi", "DELHI", "Delhi"],
         "Uttar Pradesh": ["U.P.", "UP", "Uttar Pradesh"], "Tamil Nadu": ["TamilNadu", "TN", "Tamil Nadu"],
         "West Bengal": ["W. Bengal", "West Bengal", "WB"], "Karnataka": ["Karnatak", "KARNATAKA", "Karnataka"]}
recs = []
for _, r in Bm.iterrows():
    loss = r.amount_lost * (1 + rng.normal(0, .02) if r.complaint_id < "NCRP-DA-02601" else 1)  # slight conflict in overlap
    recs.append({"ref_no": r.complaint_id, "state_name": str(rng.choice(spell.get(r.state, [r.state]))),
                 "dist": r.district, "incident_date": r.date.strftime("%d/%m/%Y"),
                 "loss_lakh": round(loss / 1e5, 3), "fraud_posed_as": r.agency, "mode": r.channel,
                 "age": int(r.victim_age), "hrs_taken_to_report": r.hours_to_report,
                 "frozen_lakh": round(r.amount_frozen / 1e5, 3)})
with open(f"{D}/state_cybercell.json", "w") as fh: json.dump({"source": "State Cyber Cell MIS", "records": recs}, fh, indent=1)

# ======================================================================================
# 2. DATA EXPLORATION & VERACITY AUDIT
# ======================================================================================
h("2. LOADING STRUCTURED (CSV) + SEMI-STRUCTURED (JSON) DATA")
a = pd.read_csv(f"{D}/ncrp_complaints.csv")
with open(f"{D}/state_cybercell.json") as fh: b = pd.json_normalize(json.load(fh), "records")
print("CSV  shape:", a.shape, "| JSON shape:", b.shape); print(a.head(4).to_string()); print(b.head(3).to_string())
print("\nDtypes (CSV):\n", a.dtypes.to_string())

h("2b. VERACITY AUDIT of CSV source")
audit = pd.DataFrame({"missing": a.isna().sum(), "missing_%": (a.isna().mean() * 100).round(2)})
print(audit[audit.missing > 0].to_string())
print("Exact duplicate rows      :", a.duplicated().sum())
print("Negative hours_to_report  :", (a.hours_to_report < 0).sum())
print("Distinct state spellings in JSON:", sorted(b.state_name.unique()))

# ======================================================================================
# 3. SCHEMA INTEGRATION, ENTITY & CONFLICT RESOLUTION
# ======================================================================================
h("3. MULTI-SOURCE SCHEMA INTEGRATION")
a = a.drop_duplicates().reset_index(drop=True)                        # tuple de-duplication
canon = list(STATES); abbr = {"MH": "Maharashtra", "UP": "Uttar Pradesh", "U.P.": "Uttar Pradesh", "TN": "Tamil Nadu",
                              "WB": "West Bengal", "NCT Delhi": "Delhi"}
def resolve_state(s):
    """Entity resolution: abbreviation dictionary first, then fuzzy string matching (difflib)."""
    if s in abbr: return abbr[s]
    m = difflib.get_close_matches(s.title(), canon, n=1, cutoff=0.8)
    return m[0] if m else s
b["state"] = b.state_name.map(resolve_state)
print("Resolved JSON states ->", sorted(b.state.unique()))
b2 = pd.DataFrame({"complaint_id": b.ref_no, "state": b.state, "district": b.dist,
                   "date": pd.to_datetime(b.incident_date, format="%d/%m/%Y").dt.strftime("%Y-%m-%d"),
                   "amount_lost": (b.loss_lakh * 1e5).round(-2), "agency": b.fraud_posed_as, "channel": b["mode"],
                   "victim_age": b.age.astype(float), "hours_to_report": b.hrs_taken_to_report,
                   "amount_frozen": (b.frozen_lakh * 1e5).round(-2)})        # unit harmonisation: lakh -> INR
overlap = set(a.complaint_id) & set(b2.complaint_id)
print(f"Overlapping complaint_ids across sources: {len(overlap)}")
cmp = a[a.complaint_id.isin(overlap)].merge(b2, on="complaint_id", suffixes=("_ncrp", "_json"))
print("Mean abs %% difference in amount_lost on overlap: %.2f%%" %
      (100 * (cmp.amount_lost_ncrp - cmp.amount_lost_json).abs().div(cmp.amount_lost_ncrp).mean()))
# Conflict rule: portal (NCRP) is authoritative; JSON only fills portal gaps / adds new ids.
df = pd.concat([a, b2[~b2.complaint_id.isin(a.complaint_id)]], ignore_index=True)
df["zone"] = df.state.map(lambda s: STATES[s][0])
df["date"] = pd.to_datetime(df.date)
df.loc[df.hours_to_report < 0, "hours_to_report"] = np.nan             # invalid -> missing
df["recovery_ratio"] = (df.amount_frozen / df.amount_lost).clip(0, 1)
df["high_recovery"] = (df.recovery_ratio >= 0.25).astype(int)
print("Integrated table:", df.shape, "| complaints by source: CSV-only/overlap -> %d, JSON-only -> %d" %
      (len(a), len(b2) - len(overlap)))
print("Missing after integration (%):\n", (df.isna().mean() * 100).round(1)[lambda s: s > 0].to_string())

# ======================================================================================
# 4. MISSING VALUE IMPUTATION  (mean / median / kNN / regression, evaluated by masking)
# ======================================================================================
h("4. MISSING-VALUE IMPUTATION BENCHMARK (victim_age)")
df["log_loss"] = np.log(df.amount_lost); df["log_hours"] = np.log1p(df.hours_to_report)
num = ["victim_age", "log_loss", "log_hours"]
comp = df.dropna(subset=num).reset_index(drop=True)
mask = rng.random(len(comp)) < 0.15; truth = comp.loc[mask, "victim_age"].values
X = comp[num].copy(); X.loc[mask, "victim_age"] = np.nan
def rmse(p): return float(np.sqrt(np.mean((p - truth) ** 2)))
res = {}
res["Mean"] = rmse(SimpleImputer(strategy="mean").fit_transform(X)[mask, 0])
res["Median"] = rmse(SimpleImputer(strategy="median").fit_transform(X)[mask, 0])
sc = StandardScaler().fit(X.fillna(X.mean()))
Xk = KNNImputer(n_neighbors=7).fit_transform(sc.transform(X)); res["kNN (k=7)"] = rmse(sc.inverse_transform(Xk)[mask, 0])
tr = ~mask; lr = LinearRegression().fit(X.loc[tr, ["log_loss", "log_hours"]], comp.loc[tr, "victim_age"])
res["Regression"] = rmse(lr.predict(X.loc[mask, ["log_loss", "log_hours"]]))
imp_df = pd.Series(res, name="RMSE (years)").round(3); print(imp_df.to_string())
print("Best method:", imp_df.idxmin())
# Final imputation: kNN for numerics, mode for categoricals
sc2 = StandardScaler().fit(df[num].fillna(df[num].mean()))
imp = KNNImputer(n_neighbors=7).fit_transform(sc2.transform(df[num])); df[num] = sc2.inverse_transform(imp)
df["hours_to_report"] = np.expm1(df.log_hours).clip(lower=0.1)
for c in ["occupation", "channel", "victim_gender"]: df[c] = df[c].fillna("Unknown")
df["amount_lost"] = np.exp(df.log_loss).round(-2)                      # keep consistent after any fills
df["amount_frozen"] = df.amount_frozen.fillna(df.amount_lost * df.recovery_ratio.median())
df["recovery_ratio"] = (df.amount_frozen / df.amount_lost).clip(0, 1)
df["high_recovery"] = (df.recovery_ratio >= 0.25).astype(int)

# ======================================================================================
# 5. OUTLIER DETECTION (Z-score & Tukey IQR) and NOISE SMOOTHING (binning)
# ======================================================================================
h("5. OUTLIER DETECTION on amount_lost")
x = df.amount_lost; z = stats.zscore(x)
q1, q3 = x.quantile([.25, .75]); iqr = q3 - q1; lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
zl = np.log(x); zz = stats.zscore(zl); q1l, q3l = zl.quantile([.25, .75]); il = q3l - q1l
out_z, out_iqr = (np.abs(z) > 3), (x > hi) | (x < lo); out_zlog = np.abs(zz) > 3; out_iqrlog = (zl > q3l + 1.5 * il) | (zl < q1l - 1.5 * il)
print(f"Raw scale : |Z|>3 flags {out_z.sum()} | IQR fences [{lo:,.0f}, {hi:,.0f}] flag {out_iqr.sum()}")
print(f"Log scale : |Z|>3 flags {out_zlog.sum()} | IQR flags {out_iqrlog.sum()}")
print("Largest 5 losses (INR):", x.nlargest(5).round(-3).astype(int).tolist())
df["is_outlier"] = out_zlog | out_iqrlog
print("Policy: keep genuine heavy-tail losses; flag log-scale outliers (n=%d) and winsorise at 99.5th pct for modelling." % df.is_outlier.sum())
cap = x.quantile(.995); df["loss_w"] = x.clip(upper=cap)

h("5b. NOISE SMOOTHING BY EQUAL-DEPTH BINNING (log loss, 10 bins)")
srt = df.log_loss.sort_values(); bins = np.array_split(srt.index, 10)
df["log_loss_smooth"] = df.log_loss
for bi in bins: df.loc[bi, "log_loss_smooth"] = df.loc[bi, "log_loss"].mean()   # smoothing by bin means
print("Noise removed: variance %.3f -> %.3f (%.1f%% retained)" % (df.log_loss.var(), df.log_loss_smooth.var(),
      100 * df.log_loss_smooth.var() / df.log_loss.var()))

# ======================================================================================
# 6. REDUNDANCY ANALYSIS  (Pearson r and Chi-square)
# ======================================================================================
h("6. REDUNDANCY / CORRELATION TESTS")
cm = df[["victim_age", "log_loss", "log_hours", "recovery_ratio"]].corr(); print(cm.round(3).to_string())
r1, p1 = stats.pearsonr(df.victim_age, df.log_loss); r2, p2 = stats.pearsonr(df.hours_to_report, df.recovery_ratio)
r3, p3 = stats.pearsonr(df.log_hours, df.recovery_ratio)
print(f"H3  age vs log-loss         : r={r1:.3f}, p={p1:.2e}")
print(f"H2  hours vs recovery ratio : r={r2:.3f}, p={p2:.2e}; log-hours r={r3:.3f}")
ct = pd.crosstab(df.agency, df.channel); chi, pc, dof, _ = stats.chi2_contingency(ct)
cv = np.sqrt(chi / (ct.values.sum() * (min(ct.shape) - 1)))
print(ct.to_string()); print(f"H4  Chi-square agency x channel: chi2={chi:.1f}, dof={dof}, p={pc:.2e}, Cramer's V={cv:.3f}")

# ======================================================================================
# 7. HYPOTHESIS TESTING: ONE-WAY ANOVA
# ======================================================================================
h("7. ONE-WAY ANOVA")
groups = [g.log_loss.values for _, g in df.groupby("agency")]
Fv, pv = stats.f_oneway(*groups)
ssb = sum(len(g) * (g.mean() - df.log_loss.mean()) ** 2 for g in groups); eta2 = ssb / ((df.log_loss - df.log_loss.mean()) ** 2).sum()
print(f"H1  log-loss ~ agency       : F={Fv:.2f}, p={pv:.2e}, eta^2={eta2:.3f}")
print(df.groupby("agency").amount_lost.agg(["count", "median", "mean"]).round(0).to_string())
df["hour_band"] = pd.cut(df.hours_to_report, [0, 1, 4, 24, 72, 1e6], labels=["<=1h", "1-4h", "4-24h", "24-72h", ">72h"])
g2 = [g.recovery_ratio.values for _, g in df.groupby("hour_band", observed=True)]
F2, p2a = stats.f_oneway(*g2); H2s, p2k = stats.kruskal(*g2)
print(f"H2  recovery ~ hour band    : F={F2:.1f}, p={p2a:.2e} | Kruskal-Wallis H={H2s:.1f}, p={p2k:.2e}")
print(df.groupby("hour_band", observed=True).recovery_ratio.agg(["count", "mean"]).round(3).to_string())

# ======================================================================================
# 8. LEAKAGE-FREE PIPELINE  (predict high_recovery; imbalanced)
# ======================================================================================
h("8. LEAKAGE-FREE scikit-learn PIPELINES (5-fold stratified CV)")
feats_num = ["victim_age", "log_loss", "log_hours"]; feats_cat = ["zone", "occupation", "agency", "channel"]
Xm = df[feats_num + feats_cat].copy(); ym = df.high_recovery
print("Class balance (high_recovery=1): %.1f%%  -> imbalance handled with class_weight='balanced'" % (100 * ym.mean()))
print("Excluded as LEAKY: amount_frozen, recovery_ratio, status (all derived from the target).")
pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), feats_num),
                         ("cat", OneHotEncoder(handle_unknown="ignore"), feats_cat)])
cv5 = StratifiedKFold(5, shuffle=True, random_state=ROLL_NO); rows = []
for nm, mdl in [("Logistic Regression", LogisticRegression(max_iter=500, class_weight="balanced")),
                ("Random Forest", RandomForestClassifier(300, class_weight="balanced", random_state=ROLL_NO, n_jobs=-1))]:
    s = cross_validate(Pipeline([("pre", pre), ("m", mdl)]), Xm, ym, cv=cv5, scoring=["roc_auc", "f1", "recall", "precision"])
    rows.append({"model": nm, **{k: round(s[f"test_{k}"].mean(), 3) for k in ["roc_auc", "f1", "recall", "precision"]}})
perf = pd.DataFrame(rows); print(perf.to_string(index=False))
rf = Pipeline([("pre", pre), ("m", RandomForestClassifier(300, class_weight="balanced", random_state=ROLL_NO, n_jobs=-1))]).fit(Xm, ym)
names = rf.named_steps["pre"].get_feature_names_out(); fi = pd.Series(rf.named_steps["m"].feature_importances_, names).nlargest(6)
print("Top RF feature importances:\n", fi.round(3).to_string())

# ======================================================================================
# 9. DATA REDUCTION: PCA, HAAR WAVELET, NUMEROSITY (regression, k-Means, stratified sample)
# ======================================================================================
h("9a. PCA")
ohe = pd.get_dummies(df[["agency", "channel", "zone"]], dtype=float)
Z = StandardScaler().fit_transform(pd.concat([df[["victim_age", "log_loss", "log_hours", "recovery_ratio"]], ohe], axis=1))
pca = PCA().fit(Z); evr = pca.explained_variance_ratio_; k95 = int(np.searchsorted(np.cumsum(evr), 0.90) + 1)
print(f"{Z.shape[1]} features -> {k95} PCs retain >=90% variance; first 5 EVR: {np.round(evr[:5], 3)}")
print("Dimensionality reduction: %.0f%% fewer columns" % (100 * (1 - k95 / Z.shape[1])))
pcs = PCA(2).fit_transform(Z)

h("9b. HAAR WAVELET on weekly total loss")
wk = df.set_index("date").amount_lost.resample("W").sum().values / 1e7          # crore INR per week
L = 128; sig = np.pad(wk[:L], (0, max(0, L - len(wk))), mode="edge")[:L]
rec, nz = haar_compress(sig, keep=24)
print(f"Signal length {L} -> kept {nz} non-zero Haar coefficients ({100 * (1 - nz / L):.0f}% compression); "
      f"reconstruction RMSE = {np.sqrt(np.mean((sig - rec) ** 2)):.3f} crore; energy retained = {100 * (rec ** 2).sum() / (sig ** 2).sum():.2f}%")

h("9c. NUMEROSITY REDUCTION")
Xr = sm = df[["victim_age", "log_hours"]].assign(c=1); lm = LinearRegression().fit(df[["victim_age", "log_hours"]], df.log_loss)
print("Parametric: log_loss ~ %.4f + %.4f*age + %.4f*log_hours  (R2=%.3f) -> 3 parameters replace %d values" %
      (lm.intercept_, *lm.coef_, lm.score(df[["victim_age", "log_hours"]], df.log_loss), len(df)))
km = KMeans(6, n_init=10, random_state=ROLL_NO).fit(Z[:, :]); df["cluster"] = km.labels_
sil = pd.Series(km.labels_).value_counts().sort_index()
print("k-Means (k=6) cluster sizes:", sil.tolist(), "| representatives = 6 centroids")
prof = df.groupby("cluster").agg(n=("amount_lost", "size"), age=("victim_age", "mean"), median_loss=("amount_lost", "median"),
                                 hours=("hours_to_report", "median"), recov=("recovery_ratio", "mean"),
                                 top_agency=("agency", lambda s: s.mode()[0])).round(2); print(prof.to_string())
strat = df.groupby(["zone", "agency"], group_keys=False).apply(lambda g: g.sample(frac=0.15, random_state=ROLL_NO))
print(f"Stratified sample (zone x agency, 15%): {len(strat)} rows | mean loss population {df.amount_lost.mean():,.0f} vs sample {strat.amount_lost.mean():,.0f}")

# ======================================================================================
# 10. TRANSFORMATION: normalisation, discretisation, concept hierarchy
# ======================================================================================
h("10. NORMALISATION (amount_lost)")
v = df[["amount_lost"]]; j = int(np.ceil(np.log10(v.amount_lost.abs().max())))
norm = pd.DataFrame({"min-max": MinMaxScaler().fit_transform(v)[:, 0], "z-score": StandardScaler().fit_transform(v)[:, 0],
                     "robust": RobustScaler().fit_transform(v)[:, 0], f"decimal(10^{j})": v.amount_lost / 10 ** j})
print(norm.describe().loc[["min", "50%", "max", "std"]].round(3).to_string())
print("Robust scaling keeps the bulk spread (std=%.2f) whereas min-max squashes it (std=%.4f) because of extreme losses." %
      (norm.robust.std(), norm["min-max"].std()))

h("10b. SUPERVISED DISCRETISATION of hours_to_report (decision-tree cut points)")
dt = DecisionTreeClassifier(max_leaf_nodes=5, min_samples_leaf=150, random_state=ROLL_NO).fit(df[["hours_to_report"]], df.high_recovery)
cuts = sorted(t for t in dt.tree_.threshold if t > 0); print("Learned cut-points (hours):", np.round(cuts, 1))
df["hours_disc"] = pd.cut(df.hours_to_report, [-1] + cuts + [1e6])
print(df.groupby("hours_disc", observed=True).high_recovery.agg(["count", "mean"]).round(3).to_string())

h("10c. CONCEPT HIERARCHY by distinct-value cardinality")
for c in ["zone", "state", "district"]: print(f"{c:9s}: {df[c].nunique()} distinct")
print("=> Hierarchy: zone (%d) > state (%d) > district (%d)" % (df.zone.nunique(), df.state.nunique(), df.district.nunique()))
df["age_group"] = pd.cut(df.victim_age, [0, 35, 50, 65, 120], labels=["<=35", "36-50", "51-65", "65+"])

# ======================================================================================
# 11. OLAP DATA CUBE
# ======================================================================================
h("11. OLAP OPERATIONS (measure: loss in INR crore)")
df["year"] = df.date.dt.year; df["quarter"] = df.date.dt.to_period("Q").astype(str); df["month"] = df.date.dt.to_period("M").astype(str)
cr = lambda s: (s.sum() / 1e7).round(2)
print("ROLL-UP month -> quarter:\n", df.groupby("quarter").amount_lost.agg(count="size", loss_cr=cr).to_string())
print("\nDRILL-DOWN zone -> state (North):\n", df[df.zone == "North"].groupby("state").amount_lost.agg(count="size", loss_cr=cr).to_string())
print("\nSLICE agency = CBI (by zone):\n", df[df.agency == "CBI"].groupby("zone").amount_lost.agg(count="size", loss_cr=cr).to_string())
print("\nDICE zone in {North, West} & year=2025 & age>=50 (by agency):\n",
      df[df.zone.isin(["North", "West"]) & (df.year == 2025) & (df.victim_age >= 50)].groupby("agency").amount_lost.agg(count="size", loss_cr=cr).to_string())
pv_t = df.pivot_table(index="state", columns="agency", values="amount_lost", aggfunc="sum", fill_value=0) / 1e7
print("\nPIVOT state x agency (INR crore):\n", pv_t.round(1).to_string())

# ======================================================================================
# 12. VISUALISATIONS (Tufte style, 200 dpi)
# ======================================================================================
h("12. FIGURES")
# F1 distribution: raw vs log vs ECDF
fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
ax[0].hist(df.amount_lost / 1e5, 60, color=C_MAIN); ax[0].set_title("(a) Loss, raw scale"); ax[0].set_xlabel("INR lakh"); ax[0].set_ylabel("Complaints")
ax[1].hist(df.log_loss, 40, color=C_MAIN); ax[1].set_title("(b) Loss, log scale"); ax[1].set_xlabel("ln(INR)")
for g, c in zip(["CBI", "ED", "TRAI/Telecom"], [C_MAIN, C_ACC, C_GREY]):
    xx, yy = ecdf(df.loc[df.agency == g, "amount_lost"] / 1e5); ax[2].plot(xx, yy, color=c, label=g)
ax[2].set_xscale("log"); ax[2].set_title("(c) ECDF by agency"); ax[2].set_xlabel("INR lakh (log axis)"); ax[2].legend(fontsize=7)
savefig(fig, f"{F}/fig1_distributions.png")
# F2 box+violin by agency
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2)); order = df.groupby("agency").log_loss.median().sort_values().index
dat = [df.loc[df.agency == a_, "log_loss"] for a_ in order]
ax[0].boxplot(dat, tick_labels=[o.split("/")[0] for o in order], showfliers=True, flierprops=dict(markersize=2, markerfacecolor=C_GREY, markeredgecolor=C_GREY),
              medianprops=dict(color=C_ACC), boxprops=dict(color=C_MAIN)); ax[0].set_title("(a) Box plot: log-loss by agency"); ax[0].set_ylabel("ln(INR)")
vp = ax[1].violinplot(dat, showmedians=True)
for b_ in vp["bodies"]: b_.set_facecolor(C_MAIN); b_.set_alpha(.6)
ax[1].set_xticks(range(1, 6)); ax[1].set_xticklabels([o.split("/")[0] for o in order]); ax[1].set_title(f"(b) Violin plot (ANOVA F={Fv:.1f}, p<0.001)")
savefig(fig, f"{F}/fig2_box_violin.png")
# F3 outliers + imputation
fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
ax[0].scatter(range(len(df)), df.log_loss, s=2, c=np.where(df.is_outlier, C_RED, C_GREY)); ax[0].set_title("(a) Outliers on log scale (red)"); ax[0].set_xlabel("Record index"); ax[0].set_ylabel("ln(INR)")
ax[1].bar(["Mean", "Median", "kNN", "Regr."], imp_df.values, color=[C_GREY, C_GREY, C_MAIN, C_GREY]); ax[1].set_title("(b) Imputation RMSE (age, yrs)"); ax[1].set_ylim(imp_df.min() * .8, imp_df.max() * 1.03)
ax[2].plot(np.arange(1, 11), srt.groupby(np.repeat(np.arange(10), [len(i) for i in bins])).mean().values, "o-", color=C_MAIN, ms=4); ax[2].set_title("(c) Bin means (smoothing)"); ax[2].set_xlabel("Equal-depth bin")
savefig(fig, f"{F}/fig3_outliers_imputation.png")
# F4 correlation heatmap + chi-square residual heat
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
im = ax[0].imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1); ax[0].set_xticks(range(4)); ax[0].set_yticks(range(4))
ax[0].set_xticklabels(["age", "ln loss", "ln hrs", "recov."], fontsize=8); ax[0].set_yticklabels(["age", "ln loss", "ln hrs", "recov."], fontsize=8); ax[0].grid(False)
for i in range(4):
    for j_ in range(4): ax[0].text(j_, i, f"{cm.values[i, j_]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(cm.values[i, j_]) > .5 else "black")
ax[0].set_title("(a) Pearson correlation matrix")
ex = np.outer(ct.sum(1), ct.sum(0)) / ct.values.sum(); resid = (ct.values - ex) / np.sqrt(ex)
im2 = ax[1].imshow(resid, cmap="PiYG", vmin=-6, vmax=6, aspect="auto"); ax[1].grid(False)
ax[1].set_xticks(range(ct.shape[1])); ax[1].set_xticklabels([c_.split()[0] for c_ in ct.columns], fontsize=8); ax[1].set_yticks(range(5)); ax[1].set_yticklabels([r_.split("/")[0] for r_ in ct.index], fontsize=8)
ax[1].set_title(f"(b) Chi-square residuals (V={cv:.2f})"); fig.colorbar(im2, ax=ax[1], shrink=.8)
savefig(fig, f"{F}/fig4_correlation_chisq.png")
# F5 PCA scree + clusters
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
ax[0].bar(range(1, 11), evr[:10], color=C_MAIN); ax[0].plot(range(1, 11), np.cumsum(evr)[:10], "o-", color=C_ACC, ms=3); ax[0].axhline(.9, ls=":", color=C_GREY); ax[0].set_title("(a) Scree plot + cumulative EVR"); ax[0].set_xlabel("Principal component")
sc_ = ax[1].scatter(pcs[:, 0], pcs[:, 1], c=df.cluster, cmap="tab10", s=3); ax[1].set_title("(b) k-Means clusters in PC space"); ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2")
ax[2].plot(sig, color=C_GREY, lw=1, label="Original (128 weeks)"); ax[2].plot(rec, color=C_ACC, lw=1.4, label=f"Haar, {nz} coeffs"); ax[2].set_xlim(0, len(wk)); ax[2].set_title("(c) Haar wavelet compression"); ax[2].set_xlabel("Week"); ax[2].set_ylabel("INR crore"); ax[2].legend(fontsize=7)
savefig(fig, f"{F}/fig5_pca_kmeans_haar.png")
# F6 golden hour
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
gb = df.groupby("hour_band", observed=True).recovery_ratio; ax[0].bar(gb.mean().index.astype(str), gb.mean().values * 100, color=C_MAIN)
for i_, v_ in enumerate(gb.mean().values * 100): ax[0].text(i_, v_ + .8, f"{v_:.0f}%", ha="center", fontsize=8)
ax[0].set_title("(a) Share of loss frozen vs reporting delay"); ax[0].set_ylabel("Mean % frozen")
ax[1].scatter(df.hours_to_report.clip(upper=200), df.recovery_ratio, s=3, alpha=.4, color=C_GREY); xs = np.linspace(0.5, 200, 200)
ax[1].plot(xs, 0.62 * np.exp(-xs / 30) * .88, color=C_RED, label="Decay trend"); ax[1].set_xlabel("Hours to report (clipped at 200)"); ax[1].set_ylabel("Recovery ratio"); ax[1].set_title(f"(b) r = {r2:.2f}"); ax[1].legend()
savefig(fig, f"{F}/fig6_golden_hour.png")
# F7 OLAP heatmap + trend
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
pvs = pv_t.loc[pv_t.sum(1).sort_values(ascending=False).index]
im = ax[0].imshow(pvs.values, cmap="Blues", aspect="auto"); ax[0].grid(False); ax[0].set_yticks(range(len(pvs))); ax[0].set_yticklabels(pvs.index, fontsize=7)
ax[0].set_xticks(range(5)); ax[0].set_xticklabels([c_.split("/")[0] for c_ in pvs.columns], fontsize=7); ax[0].set_title("(a) OLAP pivot: loss (INR crore)"); fig.colorbar(im, ax=ax[0], shrink=.8)
qs = df.groupby("quarter").amount_lost.sum() / 1e7; ax[1].bar(range(len(qs)), qs.values, color=C_MAIN); ax[1].set_xticks(range(len(qs))); ax[1].set_xticklabels(qs.index, rotation=45, fontsize=7); ax[1].set_title("(b) Roll-up: quarterly loss (INR crore)")
savefig(fig, f"{F}/fig7_olap.png")
# F8 EXECUTIVE DASHBOARD
fig = plt.figure(figsize=(11, 7)); gs = fig.add_gridspec(2, 3, hspace=.45, wspace=.3)
fig.suptitle("Digital Arrest Frauds in India - Executive Dashboard (synthetic data, n=%d)" % len(df), fontsize=12, fontweight="bold", x=.01, ha="left")
a1 = fig.add_subplot(gs[0, 0]); ms = df.groupby("month").amount_lost.agg(["size", "sum"]); a1.plot(range(len(ms)), ms["sum"] / 1e7, color=C_MAIN); a1.fill_between(range(len(ms)), ms["sum"] / 1e7, color=C_MAIN, alpha=.15)
a1.set_title("Monthly losses (INR crore)"); a1.set_xticks([0, 6, 12, 18, 23]); a1.set_xticklabels([ms.index[i] for i in [0, 6, 12, 18, 23]], fontsize=7)
a2 = fig.add_subplot(gs[0, 1]); st_ = df.groupby("state").amount_lost.sum().nlargest(8)[::-1] / 1e7; a2.barh(st_.index, st_.values, color=C_MAIN); a2.set_title("Top-8 states by loss (crore)"); a2.tick_params(labelsize=7)
a3 = fig.add_subplot(gs[0, 2]); ag = df.groupby("agency").amount_lost.median().sort_values() / 1e5; a3.barh([i.split("/")[0] for i in ag.index], ag.values, color=C_ACC); a3.set_title("Median loss by impersonated agency (lakh)"); a3.tick_params(labelsize=7)
a4 = fig.add_subplot(gs[1, 0]); a4.bar(gb.mean().index.astype(str), gb.mean().values * 100, color=C_MAIN); a4.set_title("% frozen by reporting delay"); a4.tick_params(labelsize=7)
a5 = fig.add_subplot(gs[1, 1]); ag_ = df.groupby("age_group", observed=True).amount_lost.median() / 1e5; a5.bar(ag_.index.astype(str), ag_.values, color=C_MAIN); a5.set_title("Median loss by victim age (lakh)"); a5.tick_params(labelsize=7)
a6 = fig.add_subplot(gs[1, 2]); a6.axis("off")
kp = [("Complaints", f"{len(df):,}"), ("Total loss", f"INR {df.amount_lost.sum() / 1e7:,.0f} cr"), ("Median loss", f"INR {df.amount_lost.median() / 1e5:,.1f} lakh"),
      ("Funds frozen", f"{100 * df.amount_frozen.sum() / df.amount_lost.sum():.1f}%"), ("Reported <=4h", f"{100 * (df.hours_to_report <= 4).mean():.0f}%"), ("Victims aged 50+", f"{100 * (df.victim_age >= 50).mean():.0f}%")]
for i_, (k_, v_) in enumerate(kp): a6.text(0, 1 - i_ * .17, v_, fontsize=14, fontweight="bold", color=C_MAIN, va="top"); a6.text(0, 1 - i_ * .17 - .08, k_, fontsize=8, color="#444", va="top")
savefig(fig, f"{F}/fig8_dashboard.png")

# ======================================================================================
# 13. SAVE ARTIFACTS
# ======================================================================================
df.drop(columns=["hours_disc", "hour_band", "age_group"], errors="ignore").to_csv(f"{D}/clean_integrated_complaints.csv", index=False)
summary = dict(n=len(df), total_loss_cr=float(df.amount_lost.sum() / 1e7), anova_F=float(Fv), eta2=float(eta2), r_hours_recovery=float(r2),
               r_age_loss=float(r1), chi2=float(chi), cramers_v=float(cv), pcs_for_90=k95, n_features=int(Z.shape[1]), haar_kept=nz,
               best_imputer=imp_df.idxmin(), rf_auc=float(perf.loc[1, "roc_auc"]), lr_auc=float(perf.loc[0, "roc_auc"]), sample_n=len(strat), cuts=[float(c) for c in cuts])
json.dump(summary, open(f"{O}/summary.json", "w"), indent=1); print("\nSUMMARY:", summary)
