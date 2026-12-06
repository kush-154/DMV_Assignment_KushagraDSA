# DMV Mandatory Assignments - Kushagra Agrawal (Roll No. 12413032)
Data Analytics & Visualization, IIIT Sonepat - Unit 13 (Hardcopy & GitHub Submission)

| Assignment | Theme / Topic | Script |
|---|---|---|
| 1 | Theme I - New Age Policing, AI & Cyber Security: **Topic 2, Combating Digital Arrest Frauds in India** | `topic1_digital_arrest_fraud/topic1_analysis.py` |
| 2 | Theme XII - Health & Mental Wellbeing: **Topic 45, Occupational Health and Well-Being of Uniformed Personnel** | `topic2_uniformed_wellbeing/topic2_analysis.py` |

**Data:** synthetic, generated with `np.random.seed(12413032)` (my roll number); two sources per topic (CSV + JSON) with deliberately injected
quality problems. No real person or case is represented.

## Run
```
pip install numpy pandas scipy scikit-learn matplotlib python-docx qrcode pillow
cd topic1_digital_arrest_fraud && python topic1_analysis.py     # writes data/, figures/, outputs/
cd ../topic2_uniformed_wellbeing && python topic2_analysis.py
cd .. && python report_builder/build_report.py                  # rebuilds the Word report
```
Each folder contains `data/` (raw CSV + JSON and cleaned table), `figures/` (200 dpi PNG incl. executive dashboard) and
`outputs/` (`console_output.txt`, `summary.json`). `common.py` holds the shared plotting style and a hand-coded Haar wavelet transform.

## Techniques covered (per topic)
Lifecycle & hypotheses | CSV/JSON exploration & veracity audit | schema integration, entity & conflict resolution |
mean/median/kNN/regression imputation (masking benchmark) | Z-score & IQR outliers | binning smoothing | Pearson & chi-square redundancy |
leakage-free scikit-learn pipelines | PCA, Haar wavelet | regression, k-Means, stratified sampling | robust scaling, supervised discretisation, concept hierarchy |
OLAP roll-up/drill-down/slice/dice/pivot | histogram, ECDF, box/violin, one-way ANOVA | Tufte-style executive dashboard.
