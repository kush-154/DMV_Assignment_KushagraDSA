"""
TOPIC 2 (Theme XII - Health & Mental Wellbeing; Topic No. 45)
Occupational Health and Well-Being of Uniformed Personnel - end-to-end data analytics study
Author : Kushagra Agrawal | Roll No. 12413032 | Data Science & Analytics, IIIT Sonepat

Run:  python topic2_analysis.py      (from inside this folder; writes data/, figures/, outputs/)
Data: SYNTHETIC survey, seeded with np.random.seed(12413032). No real personnel are represented.
"""
import os, sys, json, warnings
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
tufte_style(); pd.set_option("display.width", 140, "display.max_columns", 30)

# ======================================================================================
# 0. PROBLEM FORMULATION & HYPOTHESES
# ======================================================================================
h("0. PROBLEM FORMULATION")
print("""Problem : Police and CAPF personnel face long hours, irregular sleep and trauma exposure.
          We need to find which factors drive occupational stress, which groups are at highest
          risk, and whether counselling support is reaching them.
Universe: serving uniformed personnel (state police, CRPF/BSF/CISF/ITBP) in India.
Sample  : 2,400 synthetic respondents (2,000 questionnaire-CSV rows + 600 health-camp JSON rows, 200 overlap); the 2,000 questionnaire respondents form the stress-analysis sample.
H1: Mean stress (PSS-10 score) differs across posting types (one-way ANOVA).
H2: Weekly duty hours are positively correlated with stress and negatively with sleep (Pearson).
H3: The 10 PSS items collapse into a few latent factors (PCA).
H4: Counselling use is NOT independent of posting type (Chi-square).""")

# ======================================================================================
# 1. SYNTHETIC SURVEY GENERATION
# ======================================================================================
POST = {"Field/Law & Order": 0.30, "Border/Counter-insurgency": 0.18, "Traffic": 0.14, "Office/Admin": 0.20, "Investigation/Cyber": 0.10, "Training/Others": 0.08}
POST_STRESS = {"Field/Law & Order": 0.5, "Border/Counter-insurgency": 0.9, "Traffic": 0.3, "Office/Admin": -0.5, "Investigation/Cyber": 0.2, "Training/Others": -0.6}
POST_HOURS = {"Field/Law & Order": 64, "Border/Counter-insurgency": 72, "Traffic": 60, "Office/Admin": 48, "Investigation/Cyber": 58, "Training/Others": 46}
FORCE = {"State Police": 0.55, "CRPF": 0.15, "BSF": 0.10, "CISF": 0.10, "ITBP/SSB": 0.10}
RANK = {"Constable": 0.50, "Head Constable": 0.20, "SI/ASI": 0.18, "Inspector": 0.08, "DSP & above": 0.04}
N = 2400

def make_master(n):
    df = pd.DataFrame({"resp_id": [f"UP-{i:05d}" for i in range(1, n + 1)]})
    df["force"] = rng.choice(list(FORCE), n, p=list(FORCE.values()))
    df["rank"] = rng.choice(list(RANK), n, p=list(RANK.values()))
    df["posting"] = rng.choice(list(POST), n, p=list(POST.values()))
    df["gender"] = rng.choice(["Male", "Female"], n, p=[0.88, 0.12])
    df["age"] = np.clip(rng.normal(37, 8, n), 21, 59).round()
    df["service_years"] = np.clip(df.age - 22 + rng.normal(0, 2, n), 0, 37).round()
    df["weekly_hours"] = np.clip(df.posting.map(POST_HOURS) + rng.normal(0, 9, n), 36, 96).round(1)
    df["sleep_hours"] = np.clip(7.2 - 0.045 * (df.weekly_hours - 50) + rng.normal(0, .7, n), 3, 9).round(1)
    df["bmi"] = np.clip(22 + 0.12 * (df.age - 30) + rng.normal(0, 2.8, n), 16, 41).round(1)
    df["systolic_bp"] = np.clip(108 + 0.55 * (df.age - 30) + 0.9 * (df.bmi - 22) + rng.normal(0, 9, n), 90, 190).round()
    # latent stress drives 10 PSS items (0-4 each) -> built-in factor structure for PCA
    lat = 0.045 * (df.weekly_hours - 55) - 0.30 * (df.sleep_hours - 6.5) + df.posting.map(POST_STRESS) * .55 \
          + 0.15 * (df["rank"] == "Constable") + rng.normal(0, .55, n)
    items = {}
    for k in range(1, 11):
        sign = -1 if k in (4, 5, 7, 8) else 1                      # reverse-keyed PSS items
        raw = 2 + 0.95 * sign * lat + rng.normal(0, .75, n)
        items[f"pss{k}"] = np.clip(np.round(raw), 0, 4)
    df = pd.concat([df, pd.DataFrame(items)], axis=1)
    pos = df[[f"pss{k}" for k in range(1, 11)]].copy()
    for k in (4, 5, 7, 8): pos[f"pss{k}"] = 4 - pos[f"pss{k}"]    # re-code reverse items
    df["pss_total"] = pos.sum(1)
    df["burnout"] = np.clip(0.55 * df.pss_total + 0.06 * (df.weekly_hours - 55) + rng.normal(0, 3, n) + 8, 0, 60).round(1)
    df["work_life_balance"] = np.clip(np.round(4.2 - 0.045 * (df.weekly_hours - 45) + rng.normal(0, .8, n)), 1, 5)  # Likert 1-5
    df["coping"] = rng.choice(["Exercise/Yoga", "Family/Peer support", "Religious/Spiritual", "Substance use", "None"], n, p=[.20, .35, .20, .10, .15])
    pc = 1 / (1 + np.exp(-(-2.1 + 0.07 * (df.pss_total - 20) + 0.5 * (df.posting == "Office/Admin"))))
    df["uses_counselling"] = (rng.random(n) < pc * (0.45 + 0.35 * (df.force != "State Police"))).astype(int)
    df["chronic_condition"] = (rng.random(n) < 1 / (1 + np.exp(-(-3 + 0.05 * (df.age - 35) + 0.03 * (df.systolic_bp - 120) + 0.02 * df.pss_total)))).astype(int)
    return df

master = make_master(N)
# Source A: questionnaire CSV (first 2,000)
A = master.iloc[:2000].copy()
for col, p in [("sleep_hours", .07), ("bmi", .05), ("systolic_bp", .06), ("work_life_balance", .09), ("pss4", .04), ("pss7", .04), ("coping", .03)]:
    A.loc[rng.random(len(A)) < p, col] = np.nan
A.loc[rng.choice(A.index, 10, replace=False), "weekly_hours"] += 70           # impossible hours (>168/wk combined?) -> extreme outliers
A.loc[rng.choice(A.index, 8, replace=False), "bmi"] *= 2.2                    # keying errors
A.loc[rng.choice(A.index, 6, replace=False), "systolic_bp"] = 300             # sentinel/invalid
A = pd.concat([A, A.sample(30, random_state=ROLL_NO)])                        # duplicates
A.to_csv(f"{D}/survey_questionnaire.csv", index=False)
# Source B: health-camp JSON (ids 1801-2400, 200 overlap) with different keys & imperial units
recs = [{"emp_ref": r.resp_id, "unit": r.force, "designation": r["rank"],
         "duty": r.posting, "age_yrs": int(r.age), "height_weight": {"wt_lb": round(r.bmi * 1.72 ** 2 * 2.2046, 1), "ht_cm": 172},
         "bp_sys": int(r.systolic_bp), "chronic": bool(r.chronic_condition), "counselled": "Y" if r.uses_counselling else "N"}
        for _, r in master.iloc[1800:].iterrows()]
json.dump({"source": "Health camp MIS", "records": recs}, open(f"{D}/health_camp.json", "w"), indent=1)

# ======================================================================================
# 2. EXPLORATION & VERACITY AUDIT
# ======================================================================================
h("2. LOADING CSV + JSON")
a = pd.read_csv(f"{D}/survey_questionnaire.csv"); b = pd.json_normalize(json.load(open(f"{D}/health_camp.json")), "records")
print("CSV shape:", a.shape, "| JSON shape:", b.shape); print(a.head(3).iloc[:, :12].to_string()); print(b.head(2).to_string())
h("2b. VERACITY AUDIT")
au = pd.DataFrame({"missing": a.isna().sum(), "missing_%": (a.isna().mean() * 100).round(2)}); print(au[au.missing > 0].to_string())
print("Duplicate rows:", a.duplicated().sum())
print("Implausible values: weekly_hours>96:", (a.weekly_hours > 96).sum(), "| BMI>45:", (a.bmi > 45).sum(), "| systolic_bp>=250:", (a.systolic_bp >= 250).sum())
print("Reverse-keyed PSS items (4,5,7,8) need recoding before totalling.")

# ======================================================================================
# 3. INTEGRATION
# ======================================================================================
h("3. SCHEMA INTEGRATION & CONFLICT RESOLUTION")
a = a.drop_duplicates().reset_index(drop=True)
b["bmi"] = (b["height_weight.wt_lb"] / 2.2046 / (b["height_weight.ht_cm"] / 100) ** 2).round(1)      # lb/cm -> BMI (unit harmonisation)
b2 = pd.DataFrame({"resp_id": b.emp_ref, "force": b.unit, "rank": b.designation, "posting": b.duty, "age": b.age_yrs.astype(float),
                   "bmi": b.bmi, "systolic_bp": b.bp_sys.astype(float), "chronic_condition": b.chronic.astype(int),
                   "uses_counselling": (b.counselled == "Y").astype(int)})
ov = set(a.resp_id) & set(b2.resp_id); print("Overlapping respondents:", len(ov))
m = a[a.resp_id.isin(ov)].merge(b2, on="resp_id", suffixes=("_q", "_j"))
print("Agreement on counselling flag: %.1f%% | BP mean abs diff: %.2f mmHg | BMI mean abs diff: %.2f" %
      (100 * (m.uses_counselling_q == m.uses_counselling_j).mean(), (m.systolic_bp_q - m.systolic_bp_j).abs().mean(), (m.bmi_q - m.bmi_j).abs().mean()))
# Conflict rule: questionnaire row kept; JSON (clinically measured) fills missing BP/BMI.
a = a.set_index("resp_id"); j = b2.set_index("resp_id")
for c in ["bmi", "systolic_bp"]:
    idx = a.index.intersection(j.index); a.loc[idx, c] = a.loc[idx, c].fillna(j.loc[idx, c])
df = pd.concat([a.reset_index(), b2[~b2.resp_id.isin(a.index)]], ignore_index=True)
print("Integrated:", df.shape, "| respondents from JSON only:", int((~b2.resp_id.isin(a.index)).sum()))
print("Missing after integration (%):\n", (df.isna().mean() * 100).round(1)[lambda s: s > 0].to_string())

# JSON-only respondents have clinical fields but NO questionnaire -> kept as a clinical table, excluded from stress analysis
clinical = df[df.pss1.isna() & df.weekly_hours.isna()].copy(); clinical.to_csv(f"{D}/clinical_only_respondents.csv", index=False)
df = df[~df.index.isin(clinical.index)].reset_index(drop=True)
print(f"Clinical-only (JSON) respondents set aside: {len(clinical)} | analysis sample (questionnaire respondents): {len(df)}")
# Invalid values -> NaN (before imputation)
df.loc[df.systolic_bp >= 250, "systolic_bp"] = np.nan
df.loc[df.bmi > 45, "bmi"] = np.nan
items = [f"pss{k}" for k in range(1, 11)]

# ======================================================================================
# 4. IMPUTATION BENCHMARK
# ======================================================================================
h("4. IMPUTATION BENCHMARK (sleep_hours)")
num_imp = ["sleep_hours", "weekly_hours", "age", "bmi", "systolic_bp", "work_life_balance"] + items
comp = df.dropna(subset=num_imp).reset_index(drop=True); mask = rng.random(len(comp)) < .15; truth = comp.loc[mask, "sleep_hours"].values
X = comp[num_imp].copy(); X.loc[mask, "sleep_hours"] = np.nan; rm = lambda p: float(np.sqrt(np.mean((p - truth) ** 2))); res = {}
res["Mean"] = rm(SimpleImputer(strategy="mean").fit_transform(X)[mask, 0]); res["Median"] = rm(SimpleImputer(strategy="median").fit_transform(X)[mask, 0])
sc = StandardScaler().fit(X.fillna(X.mean())); res["kNN (k=7)"] = rm(sc.inverse_transform(KNNImputer(n_neighbors=7).fit_transform(sc.transform(X)))[mask, 0])
pr = [c for c in num_imp if c != "sleep_hours"]; lr = LinearRegression().fit(X.loc[~mask, pr], comp.loc[~mask, "sleep_hours"]); res["Regression"] = rm(lr.predict(X.loc[mask, pr]))
imp_df = pd.Series(res, name="RMSE (hours)").round(3); print(imp_df.to_string()); print("Best:", imp_df.idxmin())
# Final: kNN imputation on all numeric columns jointly (handles several incomplete columns at once)
scf = StandardScaler().fit(df[num_imp].fillna(df[num_imp].mean()))
df[num_imp] = scf.inverse_transform(KNNImputer(n_neighbors=7).fit_transform(scf.transform(df[num_imp])))
for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10): df[f"pss{k}"] = df[f"pss{k}"].round().clip(0, 4)
df["work_life_balance"] = df.work_life_balance.round().clip(1, 5)
df["coping"] = df.coping.fillna(df.coping.mode()[0])
for k in (4, 5, 7, 8): df[f"pss{k}_r"] = 4 - df[f"pss{k}"]                  # reverse-code
pos = [f"pss{k}_r" if k in (4, 5, 7, 8) else f"pss{k}" for k in range(1, 11)]
df["pss_total"] = df[pos].sum(1)
df["burnout"] = df.burnout.fillna(df.burnout.median()); df["service_years"] = df.service_years.fillna(df.age - 22).clip(lower=0)
for c in ["weekly_hours", "gender", "sleep_hours"]:
    if df[c].dtype == object: df[c] = df[c].fillna(df[c].mode()[0])
df["gender"] = df.gender.fillna("Male"); df["weekly_hours"] = df.weekly_hours.fillna(df.weekly_hours.median())
df["burnout"] = df.burnout.fillna(df.burnout.median())

# ======================================================================================
# 5. OUTLIERS & BINNING
# ======================================================================================
h("5. OUTLIER DETECTION")
rows = []
for c in ["weekly_hours", "bmi", "systolic_bp", "sleep_hours"]:
    x = df[c]; z = np.abs(stats.zscore(x)) > 3; q1, q3 = x.quantile([.25, .75]); i_ = q3 - q1
    iq = (x < q1 - 1.5 * i_) | (x > q3 + 1.5 * i_); rows.append({"variable": c, "Z>3": int(z.sum()), "IQR fence": int(iq.sum()),
                                                                 "lower": round(q1 - 1.5 * i_, 1), "upper": round(q3 + 1.5 * i_, 1)})
print(pd.DataFrame(rows).to_string(index=False))
q1, q3 = df.weekly_hours.quantile([.25, .75]); hi = q3 + 1.5 * (q3 - q1)
df["hours_outlier"] = df.weekly_hours > hi; print(f"Policy: weekly_hours > {hi:.0f} (n={df.hours_outlier.sum()}) are keying errors -> capped at 96.")
df["weekly_hours"] = df.weekly_hours.clip(upper=96)
for c, (lo_, hi_) in {"bmi": (15, 45), "systolic_bp": (85, 200)}.items(): df[c] = df[c].clip(lo_, hi_)
h("5b. SMOOTHING BY BIN MEANS (burnout, 8 equal-depth bins)")
s = df.burnout.sort_values(); parts = np.array_split(s.index, 8); df["burnout_smooth"] = df.burnout
for p in parts: df.loc[p, "burnout_smooth"] = df.loc[p, "burnout"].mean()
print("variance %.2f -> %.2f" % (df.burnout.var(), df.burnout_smooth.var()))

# ======================================================================================
# 6. REDUNDANCY (Pearson, Chi-square)
# ======================================================================================
h("6. REDUNDANCY ANALYSIS")
core = ["weekly_hours", "sleep_hours", "pss_total", "burnout", "work_life_balance", "bmi", "systolic_bp", "age", "service_years"]
cm = df[core].corr(); print(cm.round(2).to_string())
r_hs, p_hs = stats.pearsonr(df.weekly_hours, df.pss_total); r_sl, p_sl = stats.pearsonr(df.weekly_hours, df.sleep_hours); r_as, _ = stats.pearsonr(df.age, df.service_years)
print(f"H2  hours vs stress r={r_hs:.3f} (p={p_hs:.1e}); hours vs sleep r={r_sl:.3f} (p={p_sl:.1e})")
print(f"Redundancy: age vs service_years r={r_as:.3f} -> drop service_years from models (|r|>0.9).")
ct = pd.crosstab(df.posting, df.uses_counselling); chi, pc, dof, _ = stats.chi2_contingency(ct); cv = np.sqrt(chi / (ct.values.sum() * (min(ct.shape) - 1)))
print(ct.to_string()); print(f"H4  Chi-square posting x counselling: chi2={chi:.1f}, dof={dof}, p={pc:.2e}, Cramer's V={cv:.3f}")
print("Overall counselling uptake: %.1f%%" % (100 * df.uses_counselling.mean()))

# ======================================================================================
# 7. ANOVA
# ======================================================================================
h("7. ONE-WAY ANOVA")
grp = [g.pss_total.values for _, g in df.groupby("posting")]; Fv, pv = stats.f_oneway(*grp)
eta2 = sum(len(g) * (g.mean() - df.pss_total.mean()) ** 2 for g in grp) / ((df.pss_total - df.pss_total.mean()) ** 2).sum()
print(f"H1  PSS ~ posting : F={Fv:.2f}, p={pv:.2e}, eta^2={eta2:.3f}"); print(df.groupby("posting").pss_total.agg(["count", "mean", "std"]).round(2).sort_values("mean").to_string())
g2 = [g.pss_total.values for _, g in df.groupby("force")]; F2, p2 = stats.f_oneway(*g2); print(f"PSS ~ force       : F={F2:.2f}, p={p2:.3f} (not significant => stress is driven by posting, not parent force)")
# Tukey-style simple post-hoc: Border vs Office
t, pt = stats.ttest_ind(df[df.posting == "Border/Counter-insurgency"].pss_total, df[df.posting == "Office/Admin"].pss_total, equal_var=False)
print(f"Welch t-test Border vs Office: t={t:.2f}, p={pt:.1e}")

# ======================================================================================
# 8. LEAKAGE-FREE PIPELINE: predict high-stress
# ======================================================================================
h("8. LEAKAGE-FREE PIPELINES (target: high stress = PSS-10 >= 27 (standard 'high perceived stress' band))")
df["high_stress"] = (df.pss_total >= 27).astype(int); print("High-stress prevalence: %.1f%%" % (100 * df.high_stress.mean()))
fn = ["weekly_hours", "sleep_hours", "age", "bmi", "systolic_bp", "work_life_balance"]; fc = ["force", "rank", "posting", "gender", "coping"]
print("Excluded as LEAKY: pss1-10, pss_total, burnout (burnout is itself derived from stress).")
pre = ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", RobustScaler())]), fn), ("c", OneHotEncoder(handle_unknown="ignore"), fc)])
cv5 = StratifiedKFold(5, shuffle=True, random_state=ROLL_NO); rows = []
for nm, md in [("Logistic Regression", LogisticRegression(max_iter=500, class_weight="balanced")), ("Random Forest", RandomForestClassifier(300, class_weight="balanced", random_state=ROLL_NO, n_jobs=-1))]:
    sc_ = cross_validate(Pipeline([("pre", pre), ("m", md)]), df[fn + fc], df.high_stress, cv=cv5, scoring=["roc_auc", "f1", "recall", "precision"])
    rows.append({"model": nm, **{k: round(sc_[f"test_{k}"].mean(), 3) for k in ["roc_auc", "f1", "recall", "precision"]}})
perf = pd.DataFrame(rows); print(perf.to_string(index=False))
rf = Pipeline([("pre", pre), ("m", RandomForestClassifier(300, class_weight="balanced", random_state=ROLL_NO, n_jobs=-1))]).fit(df[fn + fc], df.high_stress)
fi = pd.Series(rf.named_steps["m"].feature_importances_, rf.named_steps["pre"].get_feature_names_out()).nlargest(6); print("Top importances:\n", fi.round(3).to_string())

# ======================================================================================
# 9. REDUCTION: PCA on PSS items, Haar, numerosity
# ======================================================================================
h("9a. PCA on the 10 PSS items (re-coded)")
P = StandardScaler().fit_transform(df[pos]); pca = PCA().fit(P); evr = pca.explained_variance_ratio_
print("EVR:", np.round(evr[:5], 3), "| cumulative PC1-2: %.1f%%" % (100 * evr[:2].sum()))
print("Kaiser criterion (eigenvalue>1):", int((pca.explained_variance_ > 1).sum()), "component(s)")
ld = pd.DataFrame(pca.components_[:2].T * np.sqrt(pca.explained_variance_[:2]), index=pos, columns=["PC1", "PC2"]).round(2); print("Loadings:\n", ld.to_string())
df["psi"] = pca.transform(P)[:, 0] * np.sign(np.corrcoef(pca.transform(P)[:, 0], df.pss_total)[0, 1])    # composite stress index
print("PC1 composite vs PSS total r = %.3f -> 10 items reduced to 1 index." % np.corrcoef(df.psi, df.pss_total)[0, 1])
Pall = StandardScaler().fit_transform(df[["weekly_hours", "sleep_hours", "pss_total", "burnout", "work_life_balance", "bmi", "systolic_bp", "age"]]); pc2 = PCA(2).fit_transform(Pall)

h("9b. HAAR WAVELET on weekly-hours profile (mean hours by service-year, 0-31)")
prof = df.groupby(df.service_years.clip(0, 31).astype(int)).weekly_hours.mean().reindex(range(32)).interpolate().values
rec, nz = haar_compress(prof, keep=8)
print(f"32 values -> {nz} coefficients; RMSE = {np.sqrt(np.mean((prof - rec) ** 2)):.2f} hrs; energy kept {100 * (rec ** 2).sum() / (prof ** 2).sum():.2f}%")

h("9c. NUMEROSITY REDUCTION")
lm = LinearRegression().fit(df[["weekly_hours", "sleep_hours"]], df.pss_total)
print("Parametric: PSS = %.2f + %.3f*hours + %.3f*sleep (R2=%.3f) -> 3 params replace %d values" % (lm.intercept_, *lm.coef_, lm.score(df[["weekly_hours", "sleep_hours"]], df.pss_total), len(df)))
km = KMeans(4, n_init=10, random_state=ROLL_NO).fit(Pall); df["cluster"] = km.labels_
cp = df.groupby("cluster").agg(n=("pss_total", "size"), hours=("weekly_hours", "mean"), sleep=("sleep_hours", "mean"), pss=("pss_total", "mean"), burnout=("burnout", "mean"),
                              counselling=("uses_counselling", "mean"), top_posting=("posting", lambda s: s.mode()[0])).round(2)
risk_order = cp.pss.sort_values(ascending=False).index.tolist(); print(cp.loc[risk_order].to_string())
print("Highest-risk cluster id:", risk_order[0])
strat = df.groupby(["posting", "force"], group_keys=False).apply(lambda g: g.sample(frac=.2, random_state=ROLL_NO))
print(f"Stratified sample (posting x force, 20%): {len(strat)} rows | mean PSS population {df.pss_total.mean():.2f} vs sample {strat.pss_total.mean():.2f}")

# ======================================================================================
# 10. TRANSFORMATION
# ======================================================================================
h("10. NORMALISATION (weekly_hours)")
v = df[["weekly_hours"]]; j = int(np.ceil(np.log10(v.weekly_hours.max())))
nm_ = pd.DataFrame({"min-max": MinMaxScaler().fit_transform(v)[:, 0], "z-score": StandardScaler().fit_transform(v)[:, 0], "robust": RobustScaler().fit_transform(v)[:, 0], f"decimal(10^{j})": v.weekly_hours / 10 ** j})
print(nm_.describe().loc[["min", "50%", "max", "std"]].round(3).to_string())
h("10b. SUPERVISED DISCRETISATION of weekly_hours (tree cut-points for high stress)")
dt = DecisionTreeClassifier(max_leaf_nodes=4, min_samples_leaf=120, random_state=ROLL_NO).fit(df[["weekly_hours"]], df.high_stress)
cuts = sorted(t_ for t_ in dt.tree_.threshold if t_ > 0); print("Cut points (hrs/week):", np.round(cuts, 1))
df["hours_band"] = pd.cut(df.weekly_hours, [0] + cuts + [200]); print(df.groupby("hours_band", observed=True).high_stress.agg(["count", "mean"]).round(3).to_string())
df["stress_band"] = pd.cut(df.pss_total, [-1, 13, 26, 40], labels=["Low (0-13)", "Moderate (14-26)", "High (27-40)"])
print("\nPSS risk bands:\n", df.stress_band.value_counts().sort_index().to_string())
h("10c. CONCEPT HIERARCHY")
for c in ["force", "rank", "posting"]: print(f"{c:8s}: {df[c].nunique()} distinct")
df["age_group"] = pd.cut(df.age, [0, 30, 40, 50, 100], labels=["<=30", "31-40", "41-50", "50+"])
df["svc_group"] = pd.cut(df.service_years, [-1, 5, 15, 40], labels=["0-5 yrs", "6-15 yrs", "16+ yrs"])

# ======================================================================================
# 11. OLAP
# ======================================================================================
h("11. OLAP OPERATIONS (measure: mean PSS, n, % counselling)")
agg = dict(n=("pss_total", "size"), mean_pss=("pss_total", "mean"), counsel_pct=("uses_counselling", lambda s: 100 * s.mean()))
print("ROLL-UP posting -> all forces by rank:\n", df.groupby("rank").agg(**agg).round(1).to_string())
print("\nDRILL-DOWN Border posting -> force x rank:\n", df[df.posting == "Border/Counter-insurgency"].groupby(["force", "rank"]).agg(**agg).round(1).head(8).to_string())
print("\nSLICE posting = Traffic (by age group):\n", df[df.posting == "Traffic"].groupby("age_group", observed=True).agg(**agg).round(1).to_string())
print("\nDICE force in {CRPF,BSF} & rank in {Constable, Head Constable} (by posting):\n",
      df[df.force.isin(["CRPF", "BSF"]) & df["rank"].isin(["Constable", "Head Constable"])].groupby("posting").agg(**agg).round(1).to_string())
pvt = df.pivot_table(index="posting", columns="svc_group", values="pss_total", aggfunc="mean", observed=True); print("\nPIVOT posting x service group (mean PSS):\n", pvt.round(1).to_string())

# ======================================================================================
# 12. FIGURES
# ======================================================================================
h("12. FIGURES")
fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
ax[0].hist(df.pss_total, 25, color=C_MAIN); ax[0].axvline(27, color=C_RED, ls="--", lw=1); ax[0].set_title("(a) PSS-10 total score"); ax[0].set_xlabel("Score (high stress >= 27)"); ax[0].set_ylabel("Respondents")
ax[1].hist(df.weekly_hours, 30, color=C_MAIN); ax[1].set_title("(b) Weekly duty hours"); ax[1].set_xlabel("Hours")
for g, c in zip(["Border/Counter-insurgency", "Field/Law & Order", "Office/Admin"], [C_RED, C_MAIN, C_GREY]):
    xx, yy = ecdf(df.loc[df.posting == g, "pss_total"]); ax[2].step(xx, yy, color=c, label=g.split("/")[0], lw=1.3)
ax[2].set_title("(c) ECDF of PSS by posting"); ax[2].set_xlabel("PSS total"); ax[2].legend(fontsize=7)
savefig(fig, f"{F}/fig1_distributions.png")
order = df.groupby("posting").pss_total.median().sort_values().index; dat = [df.loc[df.posting == o, "pss_total"] for o in order]; lab = [o.split("/")[0] for o in order]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].boxplot(dat, tick_labels=lab, flierprops=dict(markersize=2, markerfacecolor=C_GREY, markeredgecolor=C_GREY), medianprops=dict(color=C_ACC), boxprops=dict(color=C_MAIN)); ax[0].set_title("(a) Box plot: PSS by posting"); ax[0].tick_params(axis="x", labelsize=7, rotation=20)
vp = ax[1].violinplot(dat, showmedians=True)
for b_ in vp["bodies"]: b_.set_facecolor(C_MAIN); b_.set_alpha(.6)
ax[1].set_xticks(range(1, 7)); ax[1].set_xticklabels(lab, fontsize=7, rotation=20); ax[1].set_title(f"(b) Violin plot (ANOVA F={Fv:.1f}, p<0.001)")
savefig(fig, f"{F}/fig2_box_violin.png")
fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
ax[0].scatter(range(len(df)), df.weekly_hours, s=2, c=np.where(df.hours_outlier, C_RED, C_GREY)); ax[0].set_title("(a) Weekly hours; errors in red"); ax[0].set_xlabel("Record index")
ax[1].bar(["Mean", "Median", "kNN", "Regr."], imp_df.values, color=[C_GREY, C_GREY, C_GREY, C_MAIN] if imp_df.idxmin() == "Regression" else [C_GREY, C_GREY, C_MAIN, C_GREY]); ax[1].set_ylim(imp_df.min() * .8, imp_df.max() * 1.03); ax[1].set_title("(b) Imputation RMSE (sleep, hrs)")
ax[2].scatter(df.weekly_hours, df.sleep_hours, s=3, alpha=.3, color=C_GREY); xs = np.linspace(36, 96, 50); bb = np.polyfit(df.weekly_hours, df.sleep_hours, 1); ax[2].plot(xs, np.polyval(bb, xs), color=C_RED); ax[2].set_title(f"(c) Hours vs sleep (r={r_sl:.2f})"); ax[2].set_xlabel("Weekly hours"); ax[2].set_ylabel("Sleep hrs")
savefig(fig, f"{F}/fig3_outliers_imputation.png")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); lbl = ["hours", "sleep", "PSS", "burnout", "WLB", "BMI", "BP", "age", "svc yrs"]
im = ax[0].imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1); ax[0].grid(False); ax[0].set_xticks(range(9)); ax[0].set_yticks(range(9)); ax[0].set_xticklabels(lbl, fontsize=7, rotation=45); ax[0].set_yticklabels(lbl, fontsize=7)
for i in range(9):
    for j_ in range(9): ax[0].text(j_, i, f"{cm.values[i, j_]:.1f}", ha="center", va="center", fontsize=6, color="white" if abs(cm.values[i, j_]) > .5 else "black")
ax[0].set_title("(a) Pearson correlation matrix")
rt = df.groupby("posting").uses_counselling.mean().sort_values() * 100; ax[1].barh([i.split("/")[0] for i in rt.index], rt.values, color=C_MAIN); ax[1].set_title(f"(b) Counselling uptake % (chi2 V={cv:.2f})"); ax[1].tick_params(labelsize=7)
savefig(fig, f"{F}/fig4_correlation_chisq.png")
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
ax[0].bar(range(1, 11), evr, color=C_MAIN); ax[0].plot(range(1, 11), np.cumsum(evr), "o-", color=C_ACC, ms=3); ax[0].set_title("(a) Scree plot, 10 PSS items"); ax[0].set_xlabel("Component")
ax[1].scatter(pc2[:, 0], pc2[:, 1], c=df.cluster, cmap="tab10", s=3); ax[1].set_title("(b) k-Means risk clusters (PC space)"); ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2")
ax[2].plot(prof, "o-", color=C_GREY, ms=3, lw=1, label="Original (32)"); ax[2].plot(rec, color=C_ACC, lw=1.6, label=f"Haar ({nz} coeffs)"); ax[2].set_title("(c) Haar compression"); ax[2].set_xlabel("Years of service"); ax[2].set_ylabel("Mean weekly hrs"); ax[2].legend(fontsize=7)
savefig(fig, f"{F}/fig5_pca_kmeans_haar.png")
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
gh = df.groupby("hours_band", observed=True).high_stress.mean() * 100; ax[0].bar([str(i) for i in gh.index], gh.values, color=C_MAIN); ax[0].tick_params(axis="x", labelsize=7); ax[0].set_title("(a) % high stress by tree-based hour bands"); ax[0].set_ylabel("% high stress")
for i_, v_ in enumerate(gh.values): ax[0].text(i_, v_ + 1, f"{v_:.0f}%", ha="center", fontsize=8)
pvs = pvt.loc[pvt.mean(1).sort_values().index]; im = ax[1].imshow(pvs.values, cmap="Oranges", aspect="auto"); ax[1].grid(False); ax[1].set_yticks(range(len(pvs))); ax[1].set_yticklabels([i.split("/")[0] for i in pvs.index], fontsize=7)
ax[1].set_xticks(range(pvs.shape[1])); ax[1].set_xticklabels(pvs.columns, fontsize=7); ax[1].set_title("(b) OLAP pivot: mean PSS")
for i in range(pvs.shape[0]):
    for j_ in range(pvs.shape[1]): ax[1].text(j_, i, f"{pvs.values[i, j_]:.1f}", ha="center", va="center", fontsize=7, color="white" if pvs.values[i, j_] > 24 else "black")
savefig(fig, f"{F}/fig6_bands_olap.png")
fig = plt.figure(figsize=(11, 7)); gs = fig.add_gridspec(2, 3, hspace=.5, wspace=.35)
fig.suptitle("Occupational Well-Being of Uniformed Personnel - Executive Dashboard (synthetic, n=%d)" % len(df), fontsize=12, fontweight="bold", x=.01, ha="left")
a1 = fig.add_subplot(gs[0, 0]); pm = df.groupby("posting").pss_total.mean().sort_values(); a1.barh([i.split("/")[0] for i in pm.index], pm.values, color=[C_RED if v_ > 26 else C_MAIN for v_ in pm.values]); a1.set_title("Mean PSS by posting"); a1.tick_params(labelsize=7)
a2 = fig.add_subplot(gs[0, 1]); sb = df.stress_band.value_counts().sort_index(); a2.bar(["Low", "Moderate", "High"], sb.values, color=[C_GREY, C_MAIN, C_RED]); a2.set_title("Respondents by PSS risk band")
a3 = fig.add_subplot(gs[0, 2]); a3.scatter(df.weekly_hours, df.pss_total, s=3, alpha=.25, color=C_GREY); bb2 = np.polyfit(df.weekly_hours, df.pss_total, 1); a3.plot(xs, np.polyval(bb2, xs), color=C_RED); a3.set_title(f"Hours vs stress (r={r_hs:.2f})")
a4 = fig.add_subplot(gs[1, 0]); rk = df.groupby("rank").pss_total.mean().reindex(list(RANK)); a4.bar(["Const.", "HC", "SI/ASI", "Insp.", "DSP+"], rk.values, color=C_MAIN); a4.set_title("Mean PSS by rank"); a4.tick_params(labelsize=6)
a5 = fig.add_subplot(gs[1, 1]); cu = df.groupby("stress_band", observed=True).uses_counselling.mean() * 100; a5.bar(["Low", "Moderate", "High"], cu.values, color=C_ACC); a5.set_title("% using counselling by stress band")
a6 = fig.add_subplot(gs[1, 2]); a6.axis("off")
kp = [("Respondents", f"{len(df):,}"), ("High-stress (PSS>=27)", f"{100 * df.high_stress.mean():.0f}%"), ("Avg weekly duty hours", f"{df.weekly_hours.mean():.0f}"), ("Avg sleep (hrs)", f"{df.sleep_hours.mean():.1f}"), ("Counselling uptake", f"{100 * df.uses_counselling.mean():.0f}%"), ("Chronic condition", f"{100 * df.chronic_condition.mean():.0f}%")]
for i_, (k_, v_) in enumerate(kp): a6.text(0, 1 - i_ * .17, v_, fontsize=14, fontweight="bold", color=C_MAIN, va="top"); a6.text(0, 1 - i_ * .17 - .08, k_, fontsize=8, color="#444", va="top")
savefig(fig, f"{F}/fig7_dashboard.png")

df.drop(columns=["hours_band", "stress_band", "age_group", "svc_group"], errors="ignore").to_csv(f"{D}/clean_integrated_survey.csv", index=False)
summary = dict(n=len(df), anova_F=float(Fv), eta2=float(eta2), r_hours_stress=float(r_hs), r_hours_sleep=float(r_sl), chi2=float(chi), cramers_v=float(cv), pc1=float(evr[0]), pc12=float(evr[:2].sum()),
               best_imputer=imp_df.idxmin(), rf_auc=float(perf.loc[1, "roc_auc"]), lr_auc=float(perf.loc[0, "roc_auc"]), haar_kept=nz, sample_n=len(strat), cuts=[float(c) for c in cuts],
               high_stress_pct=float(100 * df.high_stress.mean()), counselling_pct=float(100 * df.uses_counselling.mean()))
json.dump(summary, open(f"{O}/summary.json", "w"), indent=1); print("\nSUMMARY:", summary)
