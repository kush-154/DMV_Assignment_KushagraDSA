"""Builds the Word report (python-docx) from the outputs of topic1_analysis.py and topic2_analysis.py.
Author: Kushagra Agrawal | Roll No. 12413032"""
import os, re, json
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
T1, T2 = (os.path.join(ROOT, p) for p in ("topic1_digital_arrest_fraud", "topic2_uniformed_wellbeing"))
OUT = os.path.join(ROOT, "DMV_Assignment_Report_KushagraAgrawal_12413032.docx")
REPO = "https://github.com/kush-154/DMV_Assignment_KushagraDSA.git"
BLACK = RGBColor(0, 0, 0)
BODY, CODEF = "Times New Roman", "Consolas"

s1 = json.load(open(f"{T1}/outputs/summary.json")); s2 = json.load(open(f"{T2}/outputs/summary.json"))
d2 = pd.read_csv(f"{T2}/data/clean_integrated_survey.csv")

def sections(path):
    txt = open(path, encoding="utf-8").read(); parts = re.split(r"={78}\n(.+)\n={78}\n", txt)
    return {parts[i].strip(): parts[i + 1].strip("\n") for i in range(1, len(parts) - 1, 2)}
C1, C2 = sections(f"{T1}/outputs/console_output.txt"), sections(f"{T2}/outputs/console_output.txt")
def sec(C, key, maxlines=14, width=104):
    k = next(k for k in C if k.startswith(key)); lines = [l for l in C[k].split("\n") if not l.startswith("[figure")]
    return "\n".join(lines[:maxlines])

# ------------------------------------------------------------------ styles
doc = Document()
def set_font(font, el, name):
    font.name = name
    rpr = el.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None: rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"): rf.set(qn(a), name)
st = doc.styles["Normal"]; set_font(st.font, st.element, BODY); st.font.size = Pt(11.5); st.font.color.rgb = BLACK
pf = st.paragraph_format; pf.space_after = Pt(5); pf.line_spacing = 1.12
for name, size, before, after in [("Heading 1", 14, 6, 8), ("Heading 2", 12, 10, 4), ("Heading 3", 11.5, 8, 3)]:
    s = doc.styles[name]; set_font(s.font, s.element, BODY); s.font.size = Pt(size); s.font.bold = True; s.font.italic = False
    s.font.color.rgb = BLACK
    for col in s.element.findall(".//" + qn("w:color")):
        for a in ("w:themeColor", "w:themeShade", "w:themeTint"):
            if col.get(qn(a)) is not None: del col.attrib[qn(a)]
    s.paragraph_format.space_before = Pt(before); s.paragraph_format.space_after = Pt(after); s.paragraph_format.keep_with_next = True
lb = doc.styles["List Bullet"]; set_font(lb.font, lb.element, BODY); lb.font.size = Pt(11.5)
sec0 = doc.sections[0]; sec0.page_width, sec0.page_height = Cm(21.0), Cm(29.7)
sec0.left_margin = Cm(2.54); sec0.right_margin = Cm(2.2); sec0.top_margin = Cm(2.2); sec0.bottom_margin = Cm(2.0)
sec0.different_first_page_header_footer = True
W = 6.3

def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color); tcPr.append(sh)
def cell_margins(table, top=40, bottom=40, left=90, right=90):
    tblPr = table._tbl.tblPr; m = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        e = OxmlElement(f"w:{k}"); e.set(qn("w:w"), str(v)); e.set(qn("w:type"), "dxa"); m.append(e)
    tblPr.append(m)
def P(text="", bold=False, italic=False, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=None, before=None, keep=False):
    p = doc.add_paragraph(); p.alignment = align
    if text:
        r = p.add_run(text); r.bold = bold; r.italic = italic
        if size: r.font.size = Pt(size)
    if after is not None: p.paragraph_format.space_after = Pt(after)
    if before is not None: p.paragraph_format.space_before = Pt(before)
    if keep: p.paragraph_format.keep_with_next = True
    return p
def H1(t, newpage=True):
    if newpage: doc.add_page_break()
    doc.add_heading(t, 1)
def H2(t): doc.add_heading(t, 2)
def CODE(text, size=7.5):
    t = doc.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.style = "Table Grid"; cell_margins(t, 70, 70, 120, 120)
    c = t.rows[0].cells[0]; c.width = Inches(W); shade(c, "F7F7F7")
    lim = int(112 * 7.2 / size); lines = []
    for ln in text.split("\n"):                       # wrap long lines with a hanging indent
        ind = len(ln) - len(ln.lstrip()) + 4
        while len(ln) > lim:
            cut = ln.rfind(" ", ind + 10, lim)
            cut = cut if cut > 0 else lim
            lines.append(ln[:cut]); ln = " " * ind + ln[cut:].lstrip()
        lines.append(ln)
    p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0; p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for i, ln in enumerate(lines):
        r = p.add_run(ln); set_font(r.font, r._element, CODEF); r.font.size = Pt(size)
        if i < len(lines) - 1: r.add_break()
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(3); sp.paragraph_format.line_spacing = 0.8
def _cap(c, t):
    a, b = t.split(":", 1); r = c.add_run(a + ":"); r.bold = True; r.font.size = Pt(10); r = c.add_run(b); r.font.size = Pt(10)
def FIG(path, cap, w=W):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2); p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Inches(w))
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.paragraph_format.space_after = Pt(8); _cap(c, cap)
def TCAP(t):
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.paragraph_format.space_after = Pt(3); c.paragraph_format.keep_with_next = True; _cap(c, t)
def TABLE(rows, widths, size=10):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; cell_margins(t)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.rows[i].cells[j]; c.width = Inches(widths[j]); p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT; r = p.add_run(str(v)); r.font.size = Pt(size)
            if i == 0: r.bold = True; shade(c, "E7E6E6")
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(4); sp.paragraph_format.line_spacing = 0.8

# ------------------------------------------------------------------ header / footer (not on cover)
fp = sec0.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r2 = fp.add_run(); r2.font.size = Pt(10)
for tag, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
    if tag: e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag)
    else: e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
    r2._r.append(e)
hp = sec0.header.paragraphs[0]; hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hr = hp.add_run("DAV Mandatory Assignments  |  Kushagra Agrawal (12413032)"); hr.font.size = Pt(9); hr.italic = True

# ================================================================== COVER
C = WD_ALIGN_PARAGRAPH.CENTER
P("INDIAN INSTITUTE OF INFORMATION TECHNOLOGY SONEPAT", bold=True, size=15, align=C, after=2, before=10)
P("Department of Information Technology", size=12, align=C, after=40)
P("Data Analytics and Visualization", bold=True, size=14, align=C, after=2)
P("Mandatory Course Assignments (Unit 13)", size=12, align=C, after=40)
P("Assignment 1", italic=True, size=11.5, align=C, after=0)
P("Combating Digital Arrest Frauds in India", bold=True, size=14, align=C, after=0)
P("Theme I: New Age Policing, Artificial Intelligence and Cyber Security (Topic 2)", size=11, align=C, after=18)
P("Assignment 2", italic=True, size=11.5, align=C, after=0)
P("Occupational Health and Well-Being of Uniformed Personnel", bold=True, size=14, align=C, after=0)
P("Theme XII: Health and Mental Wellbeing (Topic 45)", size=11, align=C, after=40)
P("Submitted by", italic=True, size=11.5, align=C, after=0)
P("Kushagra Agrawal", bold=True, size=13, align=C, after=0)
P("Roll No. 12413032", size=12, align=C, after=0)
P("Data Science and Analytics", size=12, align=C, after=0)
P("Indian Institute of Information Technology Sonepat", size=12, align=C, after=22)
P("Submitted to", italic=True, size=11.5, align=C, after=0)
P("Dr. Mukesh Mann", bold=True, size=12.5, align=C, after=0)
P("Faculty Incharge and Head, Department of Information Technology", size=11.5, align=C, after=26)
P("GitHub repository", italic=True, size=11, align=C, after=0)
P(REPO, size=11, align=C, after=4)
p = doc.add_paragraph(); p.alignment = C; p.add_run().add_picture(os.path.join(ROOT, "report_builder", "qr_github.png"), width=Inches(1.1)); p.paragraph_format.space_after = Pt(26)
t = doc.add_table(rows=2, cols=2); t.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, row in enumerate([["Signature of student: ______________________", "Signature of faculty: ______________________"], ["Date: ______________________", "Remarks: ______________________"]]):
    for j, v in enumerate(row):
        c = t.rows[i].cells[j]; c.width = Inches(3.15); pp = c.paragraphs[0]; pp.paragraph_format.space_after = Pt(10); rr = pp.add_run(v); rr.font.size = Pt(10.5)

# ================================================================== INTRODUCTION
H1("1. Introduction")
P("Unit 13 of the laboratory manual asks each student to choose two of the 46 research topics in Table 2 and carry out a complete study on each: framing the problem, "
  "exploring and cleaning the data, reducing and transforming it, and presenting the results visually. I picked one topic from Theme I and one from Theme XII so that the two "
  "studies would deal with different kinds of data. The first is a financial-crime problem built around individual complaints, where losses are heavily skewed. The second is a "
  "workforce survey of police and CAPF personnel, where most variables are bounded scores and the main question is what drives stress.")
H2("1.1 Data used")
P("Ready-made public microdata does not exist for either topic, so I used the second option allowed in the manual and generated realistic datasets in Python, with "
  "np.random.seed(12413032) so that every number in this report can be reproduced. The field layout of the first dataset follows the kind of information recorded on the "
  "national cybercrime reporting portal; the second uses the standard ten-item Perceived Stress Scale (PSS-10). For each topic I created two sources in different formats "
  "(a CSV file and a nested JSON file) and deliberately introduced the problems that real files usually have: missing entries, duplicate rows, keying errors, impossible "
  "values, misspelt names and mismatched units. Because the data is synthetic, the results show how the methods behave; they should not be quoted as real statistics.")
H2("1.2 Coverage of the course techniques")
TCAP("Table 1: Where each technique required by Unit 13 is applied")
TABLE([["Technique (Unit 13)", "Assignment 1", "Assignment 2"],
       ["Problem formulation, hypotheses, universe and sample", "2.1", "3.1"],
       ["CSV and JSON exploration, veracity audit", "2.2", "3.2"],
       ["Schema integration, entity and conflict resolution", "2.3", "3.3"],
       ["Mean, median, k-NN and regression imputation", "2.4", "3.4"],
       ["Z-score and Tukey IQR outliers, smoothing by binning", "2.4", "3.4"],
       ["Pearson r and chi-square redundancy tests, one-way ANOVA", "2.5", "3.5"],
       ["Leakage-free scikit-learn pipelines", "2.6", "3.6"],
       ["PCA, Haar wavelet, regression, k-Means, stratified sampling", "2.7", "3.7"],
       ["Normalisation, supervised discretisation, concept hierarchy", "2.8", "3.8"],
       ["OLAP roll-up, drill-down, slice, dice and pivot", "2.9", "3.9"],
       ["Histogram, ECDF, box and violin plots, executive dashboard", "2.5, 2.10", "3.5, 3.10"]], [4.1, 1.1, 1.1])
P("All analysis was done in Python with pandas, NumPy, SciPy, scikit-learn and matplotlib. PyWavelets was not available, so the Haar transform is written by hand in "
  "common.py and checked by confirming that the inverse transform reproduces the input exactly. Each analysis script runs from start to finish with a single command and "
  "regenerates the data files, the figures and the console log. The charts follow Tufte's guidance: no box frame or decorative shading, a light grid only, and one accent "
  "colour reserved for the point the chart is making.")

# ================================================================== ASSIGNMENT 1
H1("2. Assignment 1: Combating Digital Arrest Frauds in India")
H2("2.1 Problem formulation")
P("In a digital arrest fraud the caller poses as an officer of the CBI, the Enforcement Directorate, Customs or the police, keeps the victim on a video call, claims that "
  "the victim is under investigation and pressures them into transferring money to 'verify' their funds. For the police, three questions matter: who is being targeted, how "
  "much is being lost, and whether early reporting gives banks enough time to freeze the money before it moves through mule accounts. The universe for this study is all "
  "digital arrest complaints registered in 2024 and 2025, and the sample is 3,200 complaints drawn from a portal extract (2,600 records) and a state cyber cell file (800 "
  "records, 200 of which also appear in the portal extract). The hypotheses are listed in Table 2.")
TCAP("Table 2: Hypotheses for Assignment 1")
TABLE([["", "Hypothesis", "Test used"], ["H1", "Average loss differs according to the agency being impersonated", "One-way ANOVA on log loss"],
       ["H2", "The sooner a fraud is reported, the larger the share of money frozen", "Pearson r; ANOVA across delay bands"],
       ["H3", "Older victims lose larger amounts", "Pearson r"], ["H4", "The impersonated agency and the contact channel are related", "Chi-square, Cramer's V"]], [0.45, 3.6, 2.25])
H2("2.2 Data exploration and veracity audit")
P("The portal extract (ncrp_complaints.csv) has 2,640 rows and 15 columns. The cyber cell file (state_cybercell.json) stores each complaint as a nested record, uses "
  "different field names, records losses in lakh rather than rupees and writes dates as dd/mm/yyyy. The audit below found missing values in four columns, 40 rows that were "
  "exact copies of other rows, seven negative reporting delays, twelve losses that were forty times too large because of keying errors, and 27 different spellings for only "
  "15 states.")
CODE(sec(C1, "2b. VERACITY", 10))
H2("2.3 Integration of the two sources")
P("The 40 duplicate rows were removed first. State names in the JSON file were then resolved in two passes: a small dictionary handled abbreviations such as MH, U.P. and "
  "NCT Delhi, and Python's difflib matched the remaining misspellings (for example Maharastra and Karnatak) to the closest official name at a similarity cut-off of 0.8. "
  "All 27 variants were mapped to the correct 15 states. Losses were converted from lakh to rupees and dates were put into ISO format. For the 200 complaints present in both "
  "files, the recorded losses differed by 2.2 per cent on average. I treated the portal as the authoritative source and used the state file only to add the 600 complaints "
  "that the portal did not have, which gave 3,200 complaints in total. The state file does not record occupation or gender, so after merging these two fields were missing "
  "for about a fifth of the complaints; this is a structural gap rather than random loss and I have treated it as a limitation.")
H2("2.4 Missing values, outliers and smoothing")
P("To compare the imputation methods fairly, I took the complaints whose age was known, hid 15 per cent of those ages, filled them with each method and measured the error "
  "against the true values. Regression on log loss and reporting delay gave the lowest error (13.7 years), mean and median imputation were close behind (14.0 years), and "
  "k-NN did worst (15.0 years). The differences are small because age is only weakly related to the other numeric fields. For the final dataset I still used k-NN, because "
  "it fills age, loss and delay together in one step, and the extra error is under one year.")
CODE(sec(C1, "4. MISSING", 7) + "\n\n" + sec(C1, "5. OUTLIER", 7))
P("Loss amounts are log-normally distributed, and this matters for outlier detection. On the raw rupee scale the Tukey fences flag 277 complaints, because the long right "
  "tail of ordinary losses lies beyond the upper fence; the Z-score rule flags 18. After a log transform only 29 complaints fall outside the IQR fences and 9 exceed |Z| > 3, "
  "and these include the twelve keying errors. I kept genuine large losses, flagged the 29 extreme cases, and capped loss at the 99.5th percentile when fitting models. "
  "Smoothing the log loss by the means of ten equal-frequency bins kept 95.4 per cent of its variance, so the smoothing removes little real information.")
FIG(f"{T1}/figures/fig3_outliers_imputation.png", "Figure 1: (a) Outliers on the log scale shown in red; (b) imputation error for age; (c) bin means used for smoothing.")
H2("2.5 Distributions and hypothesis tests")
FIG(f"{T1}/figures/fig1_distributions.png", "Figure 2: Loss amounts on the raw scale (a) and the log scale (b), and the ECDF of loss for three impersonated agencies (c).")
P("Figure 2 shows why every test on loss uses the logarithm: the raw distribution is extremely skewed, while the log distribution is close to normal. The box and violin "
  "plots in Figure 3 compare the five impersonated agencies, and Table 3 summarises the four tests.")
FIG(f"{T1}/figures/fig2_box_violin.png", "Figure 3: Box plot and violin plot of log loss by impersonated agency.")
TCAP("Table 3: Results of the hypothesis tests")
TABLE([["", "Result", "Interpretation"],
       ["H1", f"F = {s1['anova_F']:.1f}, p < 0.001, η² = {s1['eta2']:.3f}", "Supported. Agency explains about 12% of the variation. The median loss is Rs 4.2 lakh when ED is impersonated and Rs 1.2 lakh for TRAI."],
       ["H2", f"r = {s1['r_hours_recovery']:.2f}; r = -0.71 with log delay", "Supported. The share frozen falls from 49% for reports made in 1-4 hours to 3.5% after 72 hours (ANOVA F = 669)."],
       ["H3", f"r = {s1['r_age_loss']:.2f}, p < 0.001", "Supported, but the effect is weak."],
       ["H4", f"χ² = {s1['chi2']:.0f}, df = 16, V = {s1['cramers_v']:.2f}", "Supported. CBI and ED impersonators mostly use WhatsApp or Skype video; TRAI and police impersonators mostly use ordinary calls."]], [0.45, 2.05, 3.8], size=9.5)
FIG(f"{T1}/figures/fig4_correlation_chisq.png", "Figure 4: (a) Pearson correlation matrix; (b) standardised residuals of the agency-by-channel chi-square test.")
P("Apart from the link between delay and recovery, which involves the outcome itself, no two numeric variables have a correlation above 0.15, so none of the predictors "
  "was dropped as redundant.")
H2("2.6 A leakage-free prediction pipeline")
P("As a practical check on H2, I trained classifiers to predict whether at least a quarter of the lost money would be frozen. This happens in 46 per cent of complaints. "
  "The frozen amount, the recovery ratio and the case status were left out of the predictors, since all three are calculated from the outcome. Imputation, robust scaling "
  "and one-hot encoding were placed inside a scikit-learn Pipeline, so in each of the five stratified cross-validation folds these steps were fitted on the training part "
  "only. Balanced class weights were used as a precaution against class imbalance.")
CODE(sec(C1, "8. LEAKAGE", 13))
P(f"Logistic regression reached a ROC-AUC of {s1['lr_auc']:.3f} and the random forest {s1['rf_auc']:.3f}. Reporting delay accounted for 58 per cent of the forest's "
  "feature importance, far ahead of the loss amount and the victim's age.")
H2("2.7 Data reduction")
P(f"Principal component analysis on the 19 standardised numeric and one-hot features needed {s1['pcs_for_90']} components to keep 90 per cent of the variance, and the "
  "first component explained only 11 per cent. Most of these features are close to independent, so PCA gives only a modest saving here (a third fewer columns). The Haar "
  "wavelet did much better on the weekly series of total losses: keeping the 24 largest of 128 coefficients (an 81 per cent reduction) preserved 98.2 per cent of the "
  "signal energy, and the rise in losses from mid-2025 is still clearly visible after reconstruction (Figure 5c).")
P("For numerosity reduction, a linear regression of log loss on age and log delay replaces 3,200 values with three parameters, although its R² of 0.02 means it is only a "
  "rough summary. k-Means with six clusters grouped the complaints mainly by impersonated agency; the ED and CBI clusters had the highest median losses (about Rs 4.2 and "
  f"3.4 lakh) and the TRAI cluster the lowest (Rs 1.2 lakh). A 15 per cent stratified sample by zone and agency ({s1['sample_n']} complaints) gave a mean loss of Rs 4.99 "
  "lakh against Rs 5.49 lakh for all complaints, which shows how a few very large losses make sample means unstable.")
FIG(f"{T1}/figures/fig5_pca_kmeans_haar.png", "Figure 5: (a) Scree plot with cumulative explained variance; (b) k-Means clusters on the first two components; (c) Haar wavelet reconstruction of weekly losses.")
H2("2.8 Data transformation")
P("Min-max scaling performs badly on the loss column. The largest loss is Rs 5.9 crore, so after scaling almost every other complaint is squeezed close to zero (standard "
  "deviation 0.023). Robust scaling based on the median and IQR keeps the spread of typical complaints (standard deviation 2.9), so it was used in the models; z-scores "
  "and decimal scaling were also computed for comparison. For discretisation, a decision tree trained on the high-recovery outcome chose cut-points for reporting delay at "
  "17.4, 25.8, 30.2 and 37.0 hours. The proportion of high-recovery cases falls from 84 per cent in the first band to 3 per cent in the last, a much sharper split than fixed "
  "bands give. Ordering the location attributes by their number of distinct values gives the concept hierarchy zone (5), state (15), district (45).")
H2("2.9 OLAP analysis")
P("A data cube was built with time (month, quarter, year), location (zone, state, district), impersonated agency and age group as dimensions, and complaint count, total "
  "loss and mean recovery as measures. Rolling months up to quarters shows quarterly losses rising from Rs 6.3 crore in the first quarter of 2024 to Rs 38.5 crore in the "
  "third quarter of 2025. Drilling down from the North zone to its states gives Delhi Rs 24.0 crore, Uttar Pradesh 17.3 crore, Haryana 10.8 crore and Punjab 4.1 crore. "
  "Slicing on CBI impersonation shows the North (Rs 23.2 crore) and South (Rs 17.7 crore) zones carrying most of the loss. A dice on North and West zones, the year 2025 and "
  "victims aged 50 or more shows ED impersonation (Rs 21.7 crore) overtaking CBI (Rs 16.7 crore) for that group. The state-by-agency pivot in Figure 6 identifies Delhi with "
  "ED (Rs 11.3 crore) and Maharashtra with ED (Rs 8.0 crore) as the largest cells.")
FIG(f"{T1}/figures/fig7_olap.png", "Figure 6: (a) Pivot of total loss by state and impersonated agency; (b) total loss rolled up by quarter.")
FIG(f"{T1}/figures/fig6_golden_hour.png", "Figure 7: Share of the lost amount frozen, by reporting delay.")
H2("2.10 Executive dashboard")
FIG(f"{T1}/figures/fig8_dashboard.png", "Figure 8: Executive dashboard for digital arrest frauds.", w=6.1)
H2("2.11 Findings and recommendations")
P("Losses in the data total Rs 176 crore with a median of Rs 2.8 lakh per complaint, and quarterly losses grew about six-fold over the two years. The strongest finding "
  "concerns time. When a complaint was filed within four hours, about half the money was frozen; after three days almost none was. Yet only 5 per cent of victims reported "
  "within four hours. (The under-one-hour band contains only seven complaints and is too small to interpret on its own.) Faster reporting through the 1930 helpline, combined "
  "with banks placing an automatic hold on flagged transfers, would therefore do more to recover money than any other single measure. Frauds in which ED or CBI is "
  "impersonated cost two to four times as much as the others and mostly take place over WhatsApp or Skype video, so platform action against video accounts posing as "
  "government agencies should be a priority. Five states (Delhi, Maharashtra, Uttar Pradesh, Tamil Nadu and Karnataka) account for more than half of the loss, and 60 per "
  "cent of victims are aged 50 or above, which points to awareness campaigns aimed at retired people and professionals, built around the simple message that no agency "
  "arrests anyone over a video call.")
P("Limitations: the data is synthetic and its effects were designed in; the state file lacks occupation and gender; and imputing age was only slightly better than using the mean.", italic=True, size=10.5)

# ================================================================== ASSIGNMENT 2
H1("3. Assignment 2: Occupational Health and Well-Being of Uniformed Personnel")
H2("3.1 Problem formulation")
P("Police and CAPF personnel work long and irregular hours, sleep less than recommended and are regularly exposed to stressful incidents. This study asks which factors drive "
  "perceived stress, which groups are most at risk, and whether counselling is reaching the people who need it. Stress is measured with the PSS-10 questionnaire, scored "
  "from 0 to 40 and conventionally read as low (0-13), moderate (14-26) or high (27-40). The universe is serving personnel in state police forces and the CAPFs. The data comes "
  "from a questionnaire answered by 2,000 personnel and a health-camp file of 600 clinical records, 200 of which belong to questionnaire respondents.")
TCAP("Table 4: Hypotheses for Assignment 2")
TABLE([["", "Hypothesis", "Test used"], ["H1", "Mean stress differs by type of posting", "One-way ANOVA, Welch t-test"],
       ["H2", "Longer duty hours go with higher stress and shorter sleep", "Pearson r"],
       ["H3", "The ten PSS items reflect very few underlying factors", "PCA, scree plot, Kaiser rule"], ["H4", "Use of counselling depends on posting", "Chi-square, Cramer's V"]], [0.45, 3.6, 2.25])
H2("3.2 Data exploration and veracity audit")
P("The questionnaire file has 27 columns covering force, rank, posting, age, length of service, weekly duty hours, sleep, BMI, systolic blood pressure, the ten PSS items, a "
  "burnout score, work-life balance, coping style and use of counselling. Four PSS items (4, 5, 7 and 8) are worded positively and must be reverse-scored before the total is "
  "calculated. The audit found missing values in seven columns, the highest being coping style at 17.8 per cent, together with 30 duplicate rows, ten duty-hour entries above "
  "96 hours a week, seven BMI values above 45 and six blood pressure readings of 300 mmHg, which is clearly a placeholder value.")
CODE(sec(C2, "2b. VERACITY", 12))
H2("3.3 Integration of the two sources")
P("The health-camp file records weight in pounds and height in centimetres, so BMI was recalculated in kg/m² before merging. For the 200 respondents found in both files, "
  "the counselling flag agreed in every case and systolic blood pressure differed by about 3 mmHg on average. I kept the questionnaire record and used the measured "
  "health-camp values only to fill gaps in BMI and blood pressure. The other 400 health-camp records have no questionnaire behind them and therefore no stress score. "
  "Rather than invent stress scores for them by imputation, I saved them separately as clinical_only_respondents.csv and left them out of the stress analysis, which is "
  "therefore based on 2,000 respondents.")
H2("3.4 Missing values, outliers and smoothing")
P("The masking test was repeated for sleep hours. Because sleep is closely tied to duty hours, the model-based methods did clearly better than simple ones: regression had "
  "an error of 0.67 hours, k-NN 0.75 hours and the mean 0.89 hours. As in Assignment 1, k-NN was used for the final joint fill of all numeric columns, after which the PSS "
  "items were rounded back to whole scores between 0 and 4.")
CODE(sec(C2, "4. IMPUTATION", 6) + "\n\n" + sec(C2, "5. OUTLIER", 7))
P("Unlike the loss amounts in Assignment 1, these variables are roughly symmetric, so the Z-score and IQR rules largely agree: both flag the same ten duty-hour values, which "
  "are the keying errors above the upper fence of 97 hours, and these were capped at 96 hours. BMI and blood pressure readings outside physiological limits were set to "
  "missing and imputed. Smoothing the burnout score with eight equal-frequency bins reduced its variance only slightly, from 45.8 to 44.2.")
FIG(f"{T2}/figures/fig3_outliers_imputation.png", "Figure 9: (a) Duty-hour keying errors shown in red; (b) imputation error for sleep; (c) weekly duty hours against hours of sleep.")
H2("3.5 Distributions and hypothesis tests")
FIG(f"{T2}/figures/fig1_distributions.png", "Figure 10: (a) PSS-10 scores with the high-stress threshold of 27; (b) weekly duty hours; (c) ECDF of PSS for three types of posting.")
FIG(f"{T2}/figures/fig2_box_violin.png", "Figure 11: Box plot and violin plot of PSS score by posting.")
pm = d2.groupby("posting").pss_total.agg(["count", "mean", "std"]).sort_values("mean", ascending=False)
TCAP("Table 5: PSS-10 score by type of posting")
TABLE([["Posting", "Respondents", "Mean PSS", "Std. dev."]] + [[i, int(r["count"]), f"{r['mean']:.1f}", f"{r['std']:.1f}"] for i, r in pm.iterrows()], [2.7, 1.2, 1.2, 1.2])
P(f"The ANOVA for H1 gives F = {s2['anova_F']:.0f} with p < 0.001 and η² = {s2['eta2']:.2f}, so posting alone accounts for about half of the variation in stress. Personnel in "
  "border and counter-insurgency postings average 32.0, inside the high band, while office and training staff average 12 to 13; a Welch t-test between these groups gives "
  "t = 39.2. The parent force makes no significant difference (F = 1.38, p = 0.24), so stress follows the job rather than the organisation. For H2, weekly hours correlate "
  f"with stress at r = {s2['r_hours_stress']:.2f} and with sleep at r = {s2['r_hours_sleep']:.2f}. For H4 the chi-square test is significant (χ² = {s2['chi2']:.1f}, p = 0.014) "
  f"but Cramer's V is only {s2['cramers_v']:.2f}, so the dependence is very weak; counselling use is low in every posting, at {s2['counselling_pct']:.0f} per cent overall.")
FIG(f"{T2}/figures/fig4_correlation_chisq.png", "Figure 12: (a) Pearson correlation matrix; (b) percentage of personnel using counselling, by posting.")
P("Age and years of service are correlated at r = 0.97, so years of service was treated as redundant and left out of the models. Burnout correlates with PSS at 0.89; this "
  "is expected because burnout is partly derived from stress, and it is the reason burnout is not used as a predictor in the next section.")
H2("3.6 A leakage-free prediction pipeline")
P(f"The outcome here is high stress (PSS of 27 or more), which applies to {s2['high_stress_pct']:.1f} per cent of respondents. The PSS items, the PSS total and the burnout "
  "score were all excluded from the predictors because they either define the outcome or are derived from it. The remaining predictors were duty hours, sleep, age, BMI, "
  "blood pressure, work-life balance, force, rank, posting, gender and coping style. As before, every preprocessing step was fitted inside the cross-validation folds.")
CODE(sec(C2, "8. LEAKAGE", 13))
P(f"Both models reach a ROC-AUC of about 0.91 (logistic regression {s2['lr_auc']:.3f}, random forest {s2['rf_auc']:.3f}). Duty hours and sleep are by far the most "
  "important features, which means that information already held in duty rosters and routine health checks is enough to identify most of the personnel at risk.")
H2("3.7 Data reduction")
P(f"PCA on the ten reverse-scored PSS items gives a very different picture from Assignment 1. The first component alone explains {100 * s2['pc1']:.1f} per cent of the "
  "variance, only one eigenvalue exceeds 1, and every item loads between 0.81 and 0.83 on that component. The questionnaire therefore measures a single underlying factor, "
  "and its score on the first component correlates perfectly with the PSS total, so the ten items can be replaced by one index. The Haar transform stored the 32-point "
  "profile of average duty hours by years of service in 8 coefficients while keeping 99.98 per cent of its energy.")
P(f"A regression of PSS on duty hours and sleep (PSS = 17.5 + 0.464 × hours − 3.35 × sleep, R² = 0.67) summarises the 2,000 records with three numbers. k-Means with four "
  "clusters separated a clear high-risk group of 535 personnel who work 74 hours a week, sleep 5.9 hours and average a PSS of 33.7; most of them are in border postings. "
  f"The lowest-risk cluster is mainly office staff working 45 hours with an average PSS of 10.4. A 20 per cent sample stratified by posting and force ({s2['sample_n']} "
  "respondents) has a mean PSS of 22.74, almost identical to the full sample's 22.77.")
FIG(f"{T2}/figures/fig5_pca_kmeans_haar.png", "Figure 13: (a) Scree plot of the ten PSS items; (b) k-Means clusters; (c) Haar reconstruction of the duty-hours profile.")
H2("3.8 Data transformation")
P("After the keying errors were capped, duty hours have no extreme values, so min-max, z-score, robust and decimal scaling all behave sensibly here, in contrast with the loss "
  "column in Assignment 1. A decision tree trained on the high-stress outcome placed cut-points for weekly duty hours at 54.9, 62.2 and 68.2 hours. The share of personnel "
  "with high stress rises from 4 per cent below 55 hours to 85 per cent above 68 hours, which suggests about 55 hours a week as a practical warning level. PSS scores were "
  "also grouped using the standard bands, giving 421 low, 808 moderate and 771 high scorers. Age and years of service were grouped into bands for use in the data cube.")
H2("3.9 OLAP analysis")
P("The cube uses posting, force, rank, age group and length of service as dimensions, with respondent count, mean PSS and percentage using counselling as measures. Rolling "
  "up to rank shows almost no difference, with means between 22.0 and 23.4, so seniority offers no protection. Drilling down within border postings to force and rank shows "
  "BSF and CISF constables averaging 33.0 and 33.5, although many cells at this level have fewer than ten people and should be read with care. Slicing on traffic duty "
  "shows stress peaking among personnel aged 31 to 40. A dice on CRPF and BSF constables and head constables gives means of 31.2 in border postings, 27.5 in field postings "
  "and 13.2 in office postings. The pivot of posting against length of service (Figure 14b) shows stress rising slightly with service in border postings (30.8 to 32.5) and "
  "field postings (25.3 to 27.1), but these changes are small next to the gap of about 18 points between border and office work.")
FIG(f"{T2}/figures/fig6_bands_olap.png", "Figure 14: (a) Share with high stress in each duty-hour band chosen by the tree; (b) mean PSS by posting and length of service.")
H2("3.10 Executive dashboard")
FIG(f"{T2}/figures/fig7_dashboard.png", "Figure 15: Executive dashboard for occupational well-being.", w=6.1)
H2("3.11 Findings and recommendations")
P("The type of posting is the main driver of stress: border and field personnel average PSS scores of 32 and 26.5, compared with 12 to 13 for office and training staff, "
  f"while force and rank make little difference. In total, {s2['high_stress_pct']:.0f} per cent of respondents fall in the high-stress band, and duty hours are the strongest "
  "single predictor. The tree-based bands show the risk rising steeply beyond about 55 hours a week, which supports capping routine duty at around 55 to 60 hours and "
  "rotating border and field personnel through less demanding postings on a fixed cycle. Sleep falls by roughly 0.6 hours for every ten additional weekly hours, so duty "
  f"rosters should also protect rest periods. Only {s2['counselling_pct']:.0f} per cent of personnel use counselling, and even in the high-stress band the figure is just "
  "13 per cent, which argues for moving from voluntary counselling to regular, confidential screening of the high-risk group identified by the clustering. Because a model "
  "using only roster and health data reaches an AUC of 0.91, a monthly dashboard could flag units at risk without asking personnel to fill in further questionnaires.")
P("Limitations: the data is synthetic and its effects were designed in; the PSS bands are a screening measure, not a clinical diagnosis; small OLAP cells are unreliable; and the 400 clinical-only records could not be used for the stress analysis.", italic=True, size=10.5)

# ================================================================== CONCLUSION
H1("4. Comparison and Conclusion")
TCAP("Table 6: Summary of the two studies")
TABLE([["", "Assignment 1: Digital arrest frauds", "Assignment 2: Personnel well-being"],
       ["Records analysed", "3,200 complaints (CSV and JSON)", "2,000 respondents (plus 400 clinical-only records)"],
       ["Main data problems", "Skewed losses, misspelt state names, lakh vs rupees", "Reverse-scored items, pounds vs kg, impossible values"],
       ["Best imputation method", "Regression (13.7 years error)", "Regression (0.67 hours error)"],
       ["Key test result", f"ANOVA F = {s1['anova_F']:.0f}; r (delay, recovery) = {s1['r_hours_recovery']:.2f}", f"ANOVA F = {s2['anova_F']:.0f}; r (hours, stress) = {s2['r_hours_stress']:.2f}"],
       ["Dimensionality reduction", f"PCA needs {s1['pcs_for_90']} of 19 components; Haar saves 81%", "One component explains 67%; Haar saves 75%"],
       ["Pipeline ROC-AUC", f"{s1['lr_auc']:.2f} (logistic), {s1['rf_auc']:.2f} (forest)", f"{s2['lr_auc']:.2f} (logistic), {s2['rf_auc']:.2f} (forest)"]], [1.55, 2.4, 2.35], size=9.5)
P("Working through the same set of techniques on two very different datasets made it clear that most preprocessing decisions depend on the shape of the data. Outlier rules "
  "applied to raw rupee amounts flagged hundreds of ordinary complaints, while the same rules worked well on bounded survey variables. Testing the imputation methods by "
  "hiding known values showed that the most elaborate method is not automatically the best, since k-NN came last on age in the first study. PCA reduced ten questionnaire "
  "items to a single index in the second study but saved little on the mostly independent features of the first, so dimensionality reduction has to be justified by the "
  "correlation structure rather than applied by default. Keeping every fitted step inside a pipeline was what made the cross-validated scores trustworthy. Finally, the "
  "chi-square result for counselling was statistically significant but practically negligible (V = 0.08), a reminder that effect sizes should be reported alongside p-values.")
H2("References")
for t in ["[1] M. Mann, Experiments for Data Analytics and Visualization: Lab Manual, Department of Information Technology, IIIT Sonepat.",
          "[2] J. Han, M. Kamber and J. Pei, Data Mining: Concepts and Techniques, 3rd ed., Morgan Kaufmann, 2011.",
          "[3] S. Cohen, T. Kamarck and R. Mermelstein, \"A global measure of perceived stress,\" Journal of Health and Social Behavior, vol. 24, pp. 385-396, 1983.",
          "[4] E. R. Tufte, The Visual Display of Quantitative Information, 2nd ed., Graphics Press, 2001.",
          "[5] F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011."]:
    p = P(t, size=10.5, align=WD_ALIGN_PARAGRAPH.LEFT, after=2); p.paragraph_format.left_indent = Cm(0.7); p.paragraph_format.first_line_indent = Cm(-0.7)

# ================================================================== APPENDIX
H1("Appendix A: Selected Program Code")
P("The complete, commented source code, the generated datasets, all figures and the full console logs are in the GitHub repository given on the cover page. The repository "
  "contains common.py (plotting style, ECDF and Haar transform), one folder for each assignment with its analysis script and data, figures and outputs sub-folders, and "
  "report_builder/build_report.py, which produces this document. The listings below show the key steps.")
def grab(path, start, end):
    L = open(path, encoding="utf-8").read().split("\n"); i = next(k for k, l in enumerate(L) if start in l); j = next(k for k in range(i + 1, len(L)) if end in L[k])
    return "\n".join(l.rstrip() for l in L[i:j]).rstrip()
def LST(t): P(t, bold=True, size=10.5, align=WD_ALIGN_PARAGRAPH.LEFT, after=2, keep=True)
LST("A.1  Haar wavelet transform (common.py)")
CODE(grab(f"{ROOT}/common.py", "def haar_dwt", "def h(title)"), 7.2)
LST("A.2  Entity resolution of state names (Assignment 1)")
CODE(grab(f"{T1}/topic1_analysis.py", "def resolve_state", 'b["state"] = b.state_name'), 7.2)
LST("A.3  Imputation benchmark by masking known values (Assignment 1)")
CODE(grab(f"{T1}/topic1_analysis.py", "comp = df.dropna(subset=num)", "# Final imputation"), 7.2)
LST("A.4  Leakage-free pipeline with stratified cross-validation (Assignment 1)")
CODE(grab(f"{T1}/topic1_analysis.py", "pre = ColumnTransformer", 'perf = pd.DataFrame(rows)'), 7.2)
LST("A.5  Reverse scoring and PCA of the PSS items (Assignment 2)")
CODE(grab(f"{T2}/topic2_analysis.py", "for k in (4, 5, 7, 8): df[f\"pss{k}_r\"]", "df[\"burnout\"] = df.burnout.fillna(df.burnout.median()); df[\"service_years\"]")
     + "\n\n" + grab(f"{T2}/topic2_analysis.py", "P = StandardScaler().fit_transform(df[pos])", "Pall = StandardScaler()"), 7.2)

H1("Appendix B: Console Output")
P("Selected console output from the two scripts. The full logs are saved as outputs/console_output.txt in each assignment folder.")
LST("B.1  Assignment 1: OLAP operations")
CODE(sec(C1, "11. OLAP", 60), 7.0)
LST("B.2  Assignment 2: ANOVA, PCA and clustering")
CODE(sec(C2, "7. ONE-WAY", 12) + "\n\n" + sec(C2, "9a. PCA", 16) + "\n\n" + sec(C2, "9c. NUMEROSITY", 10), 7.0)
LST("B.3  Assignment 2: OLAP operations")
CODE(sec(C2, "11. OLAP", 70), 7.0)

doc.core_properties.author = "Kushagra Agrawal"; doc.core_properties.title = "DAV Mandatory Assignments"
doc.save(OUT); print("saved", OUT)
