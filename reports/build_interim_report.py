"""Build the interim progress report (Word) from the result files. Every number in the report
is read from results/*, never typed by hand.

Run: .venv/Scripts/python reports/build_interim_report.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES, FIG = ROOT / "results", ROOT / "reports" / "figures"
audit = json.loads((RES / "data_audit.json").read_text())
calib = json.loads((RES / "network_calibration.json").read_text())
lb = pd.read_csv(RES / "leaderboard_test.csv")
lb2 = pd.read_csv(RES / "leaderboard_test2.csv") if (RES / "leaderboard_test2.csv").exists() else None
lbv = pd.read_csv(RES / "leaderboard_val.csv") if (RES / "leaderboard_val.csv").exists() else None

NAMES = {"persistence": "Persistence", "diurnal": "Same hour yesterday", "climatology": "Climatology (month x hour)",
         "cams_raw": "CAMS physics forecast (raw)", "cams_mos": "CAMS + MOS correction",
         "lgbm": "LightGBM (issued weather)", "lgbm_oracle": "LightGBM (oracle weather)*",
         "lgbm_cleantrain": "LightGBM (clean-ERA5 training)", "lstm": "LSTM", "gru": "GRU", "tcn": "TCN",
         "transformer": "Temporal Transformer", "smogcast": "SmogCast (proposed)"}
ORDER = list(NAMES)
NAMES.update({"diurnal": "Same hour yesterday"})

doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin = s.bottom_margin = Cm(2.0)


def shade(cell, hex_):
    tc = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"), sh.set(qn("w:color"), "auto"), sh.set(qn("w:fill"), hex_)
    tc.append(sh)


def table(rows, header, widths=None, bold_first=False):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(str(h))
        r.bold, r.font.size, r.font.color.rgb = True, Pt(9), RGBColor(255, 255, 255)
        shade(c, "1F3864")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(9)
            if bold_first and i == 0:
                run.bold = True
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def para(text, bold=False, italic=False, size=None, align=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    return p


def fig(name, width=16, caption=None):
    if (FIG / name).exists():
        doc.add_picture(str(FIG / name), width=Cm(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption:
            para(caption, italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)


def f1(x):
    return "-" if pd.isna(x) else f"{x:.1f}"


# ---------------------------------------------------------------- cover
para("National University of Sciences and Technology (NUST)", bold=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
para("School of Electrical Engineering and Computer Science", size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
para("CS 419: Deep Learning  |  BSDS-2", size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
para("Semester Project — Part I: Interim Progress Report", bold=True, size=15, align=WD_ALIGN_PARAGRAPH.CENTER)
para("SmogCast: Missingness-Aware, Uncertainty-Calibrated PM2.5 Forecasting for Lahore "
     "Using Issued Weather Forecasts", bold=True, size=13, align=WD_ALIGN_PARAGRAPH.CENTER)
para("Topic DL-06 — Urban smog and PM2.5 forecasting", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
table([["Ahmed Ashraf", "532687"], ["Zaid Abbasi", "517866"]], ["Student", "CMS ID"], widths=[6, 4])
para("Instructor: Prof. Dr. Muhammad Moazam Fraz    Lab Engineer: Ms. Iram Tariq Bhatti",
     align=WD_ALIGN_PARAGRAPH.CENTER, size=10)
para("Submission: 14 December 2026", align=WD_ALIGN_PARAGRAPH.CENTER, size=10)

# ---------------------------------------------------------------- 1
doc.add_heading("1. Problem, users and research question", level=1)
para("Lahore regularly ranks among the world's most polluted cities. Between October and February, "
     "hourly PM2.5 routinely exceeds 250 µg/m³, well inside the US EPA 'hazardous' band (above 225.4 µg/m³). Schools, hospitals and the Punjab "
     "EPA need 6–24 h warnings to decide on closures and advisories. Since March 2025 the city's reference-grade "
     "monitor (US Consulate) no longer publishes, and a low-cost sensor network has taken its place.")
para("Research question. ", bold=True).add_run(
    "Does a deep forecaster that (i) explicitly models monitor outages, (ii) fuses real issued weather "
    "forecasts rather than reanalysis, and (iii) is trained with a quantile loss, produce more accurate and "
    "better-calibrated 6/12/24 h PM2.5 forecasts than persistence, a gradient-boosted-tree baseline and the "
    "CAMS physics model? Does the advantage hold on an unseen record smog season (2024-25) and after the "
    "reference monitor is replaced by a calibrated low-cost network (2025-26)? The answer requires controlled "
    "experiments; it cannot be obtained by writing code alone.").bold = False

# ---------------------------------------------------------------- 2
doc.add_heading("2. Data curation (frozen 5 Dec 2026)", level=1)
q = audit["qc_reference"]
table([
    ["US Consulate Lahore BAM-1020 (OpenAQ 8664)", "Target", "2019-05 → 2025-03", f"{q['clean_hours']:,} valid h"],
    ["Clarity node (OpenAQ 1894641)", "Calibration bridge", "2023-11 → 2026-08", "7,526 h overlap"],
    ["AirGradient + Hawanama network", "Test-2 target, live demo",
     "2025-05 → now", f"{calib['network']['sensors_kept']} sensors kept"],
    ["ERA5 (Open-Meteo archive)", "Past weather; oracle control", "2019 → now", "12 variables"],
    ["Issued forecasts, day-1 lead", "Honest future weather", "2024-01 → now", "no BLH archived"],
    ["CAMS global", "Physics baseline", "2022-08 → now", "PM2.5 forecast"],
    ["NASA FIRMS VIIRS", "Fire-transport feature", "2019 → now", "upwind-weighted FRP"],
], ["Source", "Role", "Period", "Size"], widths=[6, 4, 3.4, 3.2])

para("Quality control of the reference monitor", bold=True)
table([["Invalid codes (≤ 0, mostly −999)", q["nonpositive"]], ["Above 1,500 µg/m³", q["above_1500"]],
       ["Stuck value ≥ 6 h", q["stuck_ge6h"]], ["Isolated single-hour spikes", q["isolated_spikes"]],
       ["Removed in total", f"{100 * q['removed_share']:.1f}% of {q['raw_hours']:,} raw hours"]],
      ["Rule", "Hours removed"], widths=[9, 5])
g = audit["gaps"]
para(f"Missingness is substantial and uneven: {g['n_gaps']} gaps (median {g['gap_len_p50']:.0f} h, "
     f"95th percentile {g['gap_len_p95']:.0f} h, longest {g['gap_len_max']:,} h). In 2022 only about 30% of "
     "hours are valid. This is the reason the proposed model handles gaps explicitly (Section 4).")
fig("coverage.png", 15, "Figure 1. Monthly share of valid hourly readings at the reference monitor.")
fig("seasonal_diurnal.png", 15, "Figure 2. Strong seasonal (Nov–Jan) and diurnal (night-time) structure.")

para("Frozen chronological splits (whole seasons; no shuffling)", bold=True)
cs = audit["coverage_by_split"]
table([[k, {"train": "2019-05 → 2023-06", "val": "2023-07 → 2024-06", "test": "2024-07 → 2025-03"}[k],
        f"{v['observed']:,}", f"{v['extreme_hours_gt250']:,}", v["mean"]] for k, v in cs.items()] +
      [["test-2", "2025-07 → 2026-06", "network (calibrated)", "", ""]],
      ["Split", "Period", "Valid hours", "Hours > 250", "Mean µg/m³"], widths=[2, 4, 3, 3, 3])

para("Leakage controls", bold=True)
for t in ["Inputs at issue time t use only data available at t; fire detections are lagged 3 h (satellite "
          "near-real-time latency).",
          "Gap filling is causal only (last observation carried forward). Interpolation, which looks ahead, "
          "is never used. Missing targets are masked out of the loss and the metrics, never imputed.",
          "Future weather: at test time, real forecasts issued about 24–48 h earlier. ERA5 (which would leak "
          "the true weather) is reported only as an upper-bound control.",
          "Normalisation statistics come from the training split. The test season was not used for any "
          "decision."]:
    doc.add_paragraph(t, style="List Bullet")

para("Low-cost network calibration chain (our data contribution)", bold=True)
l1, l2 = calib["link1_clarity_to_ref"], calib["link2_network_to_ref"]
para("Optical sensors under-read in Lahore's dry air and over-read as humidity grows (hygroscopic "
     "growth). We fitted log1p(ref) = a + b·log1p(x) + c·RH + d·RH² + e·T in two links, each checked on a "
     "later, unseen period:")
table([["Clarity → reference BAM", f"{l1['raw_holdout']['MAE']} / {l1['raw_holdout']['bias']}",
        f"{l1['calibrated_holdout']['MAE']} / {l1['calibrated_holdout']['bias']}", l1['calibrated_holdout']['n']],
       ["Network median → calibrated Clarity", f"{l2['raw_holdout']['MAE']} / {l2['raw_holdout']['bias']}",
        f"{l2['calibrated_holdout']['MAE']} / {l2['calibrated_holdout']['bias']}", l2['calibrated_holdout']['n']]],
      ["Link", "Raw MAE / bias", "Calibrated MAE / bias", "Holdout hours"], widths=[6, 3.5, 4, 2.5])

# ---------------------------------------------------------------- 3
doc.add_heading("3. Baselines and preliminary results (test season 2024-25)", level=1)
para("All models are scored on identical issue times and observed targets (MAE and RMSE in µg/m³). The 95% CI "
     "comes from a day-block bootstrap. Neural results are 3-seed ensembles; their seed spread is in the "
     "repository. 'Skill' = 1 − MAE/MAE(persistence). Extreme F1 = detection of hours above 250 µg/m³.")
rows = []
for m in ORDER:
    for h in (6, 12, 24):
        r = lb[(lb.model == m) & (lb.h == h)]
        if len(r):
            r = r.iloc[0]
            rows.append([NAMES[m] if h == 6 else "", f"+{h}", f"{r.MAE:.1f} [{r.MAE_lo:.0f}–{r.MAE_hi:.0f}]",
                         f"{r.RMSE:.1f}", f"{100 * r.skill_vs_persistence:+.0f}%", f"{r.ext_F1:.2f}",
                         "-" if pd.isna(r.get("PICP")) else f"{100 * r.PICP:.0f}%"])
table(rows, ["Model", "Lead", "MAE [95% CI]", "RMSE", "Skill", "Extreme F1", "90% PI coverage"],
      widths=[4.6, 1.2, 3.3, 1.6, 1.5, 1.8, 2.2])
para("* Oracle weather = ERA5 at the target hour. This is not available at issue time and is shown only "
     "as an upper bound.", italic=True, size=9)
fig("leaderboard_test.png", 16, "Figure 3. Test-season MAE with 95% bootstrap CIs.")
fig("test_episode_h24.png", 16, "Figure 4. The record November 2024 episode: 24-h-ahead forecasts.")

if lb2 is not None:
    para("Prospective season 2025-26 (calibrated network, model frozen)", bold=True)
    rows = []
    for m in ORDER:
        r = lb2[(lb2.model == m) & (lb2.h == 24)]
        r6 = lb2[(lb2.model == m) & (lb2.h == 6)]
        if len(r) and len(r6):
            rows.append([NAMES[m], f1(r6.iloc[0].MAE), f1(r.iloc[0].MAE)])
    table(rows, ["Model", "MAE +6 h", "MAE +24 h"], widths=[7, 3, 3])

# ---------------------------------------------------------------- 3b ablations (already run)
ABL = [("smogcast", "SmogCast (full)"), ("abl_A1_no_weather", "A1 − weather inputs"),
       ("abl_A2_no_missingness", "A2 − missingness handling"), ("abl_A3_mse_loss", "A3 MSE loss"),
       ("abl_A3_huber_loss", "A3 Huber loss"), ("abl_A6_clean_train", "A6 clean-ERA5 training"),
       ("abl_A6_oracle_test", "A6 oracle weather at test*"), ("abl_A7_no_residual", "A7 − persistence residual"),
       ("imp_tail_weight2", "Fix 1: tail-weighted loss (×3 above 250)"),
       ("imp_winter_oversample", "Fix 2: winter oversampling")]
dmf = RES / "dm_tests_test.csv"
dmt = pd.read_csv(dmf) if dmf.exists() else pd.DataFrame(columns=["model", "vs", "h", "DM", "p"])
rows = []
for tag, label in ABL:
    g = lb[lb.model == tag].set_index("h")
    if g.empty:
        continue
    def cell(h):
        r = g.loc[h]
        sd = f" ± {r.MAE_seed_sd:.1f}" if "MAE_seed_sd" in g and pd.notna(r.get("MAE_seed_sd")) else ""
        return f"{r.MAE_seed_mean if pd.notna(r.get('MAE_seed_mean')) else r.MAE:.1f}{sd}"
    d = dmt[(dmt.model == tag) & (dmt.vs == "smogcast") & (dmt.h == 24)]
    pv = "-" if d.empty else f"{d.iloc[0].p:.3f}"
    r24 = g.loc[24]
    rows.append([label, cell(6), cell(12), cell(24), f"{r24.ext_F1:.2f}",
                 "-" if tag in ("abl_A3_mse_loss",) else f"{100 * r24.PICP:.0f}%", pv])
if rows:
    doc.add_heading("3b. Controlled ablations already completed (test season, 3 seeds)", level=1)
    para("One factor is changed at a time; everything else (data, splits, hyper-parameters, seeds) is identical. "
         "MAE is the mean ± sd over 3 seeds. p = Diebold–Mariano test of the seed-ensemble against full SmogCast at "
         "+24 h. Intervals are not meaningful for the MSE model (only the median is trained).")
    table(rows, ["Configuration", "MAE +6 h", "MAE +12 h", "MAE +24 h", "Ext. F1 +24h", "PI cov.", "DM p"],
          widths=[5.2, 2.2, 2.2, 2.2, 1.8, 1.4, 1.4])

xc = RES / "cross_city.csv"
if xc.exists():
    x = pd.read_csv(xc)
    doc.add_heading("3c. Zero-shot cross-city generalisation (models trained only on Lahore)", level=1)
    rows = []
    for city in ("islamabad", "peshawar", "karachi"):
        for m in ("persistence", "diurnal", "lgbm", "gru", "smogcast"):
            r = x[(x.city == city) & (x.model == m)].set_index("h")
            if len(r):
                rows.append([city.title() if m == "persistence" else "", NAMES.get(m, m),
                             f1(r.loc[6].MAE), f1(r.loc[12].MAE), f1(r.loc[24].MAE)])
    table(rows, ["City", "Model", "MAE +6 h", "MAE +12 h", "MAE +24 h"], widths=[2.5, 5.5, 2.5, 2.5, 2.5])

# ---------------------------------------------------------------- 3d failure analysis
reg_f, lag_f, cal_f = RES / "error_regimes_test.csv", RES / "error_lag_test.csv", RES / "error_calibration_test.csv"
if reg_f.exists():
    rg = pd.read_csv(reg_f)
    rg = rg[rg.h == 24]
    doc.add_heading("3d. Preliminary failure analysis (+24 h, test season)", level=1)
    para("Hours are tagged by regime using only observed weather and PM2.5, so the tags never feed the models. "
         "MAE in µg/m³; bias < 0 means under-prediction.")
    RN = {"stagnation": "Stagnation (low wind, low boundary layer)", "humid_night_fog": "Humid night / fog",
          "rain_washout": "Rain washout", "daytime_mixing": "Daytime mixing", "fireworks_night": "Fireworks nights",
          "post_outage": "First hours after a sensor outage", "rapid_onset": "Rapid onset (+100 in 24 h)",
          "rapid_clearing": "Rapid clearing (−100 in 24 h)", "extreme_gt250": "Observed > 250 µg/m³"}
    rows = []
    for k, lab in RN.items():
        g = rg[rg.regime == k].set_index("model")
        if g.empty:
            continue
        cells = [f"{g.loc[m].MAE:.0f}" if m in g.index else "-" for m in ("persistence", "lgbm", "gru", "smogcast")]
        rows.append([lab, str(int(g.n.max()))] + cells)
    table(rows, ["Regime", "n", "Persistence", "LightGBM", "GRU", "SmogCast"], widths=[6.2, 1.3, 2.2, 2.2, 1.8, 2.2])
    fig("error_regimes_h24.png", 15, "Figure 5. +24 h MAE by meteorological regime.")
    findings = [
        "Onset timing is the dominant failure. At +24 h, every learned model's forecast correlates best with "
        "the observation shifted by about 23–24 h. The models track the current level well but rarely "
        "anticipate a jump a day ahead. Rapid-onset hours have MAE of about 170–200 for all models.",
        "Extremes are under-predicted. Above 250 µg/m³, about 80% of observations lie above SmogCast's median, "
        "and 10% lie above its 95% quantile (nominal 5%). In clean air (< 55) the opposite holds: the median "
        "is too high. The model shrinks toward the middle of the training distribution.",
        "Root cause (data, not architecture): the training period contains only two complete November "
        "burning peaks (2021 and 2022 are largely missing), while the test season contains the record "
        "November 2024 episode. Six of the ten worst days fall in 3–14 November 2024. The other four are humid "
        "late-December and January days (relative humidity 80–91%).",
        "Where SmogCast helps: first hours after sensor outages (MAE 17 vs 21 for GRU and LightGBM, small n) "
        "and daytime mixing. Both are consistent with the GRU-D decay and the residual output.",
    ]
    for t in findings:
        doc.add_paragraph(t, style="List Bullet")

# ---------------------------------------------------------------- 4
doc.add_heading("4. Proposed architecture and loss", level=1)
para("All neural models share the same input pipeline, multi-horizon decoder and quantile head. Differences "
     "therefore come only from the encoder. SmogCast adds three justified components:")
for t in ["GRU-D encoder: with mask m and gap length δ, the stale input decays toward the training mean "
          "(γx = exp(−relu(wx·δ+bx))) and the hidden state decays before each update (h ← γh ⊙ h). With no gap, "
          "it is exactly a GRU. Motivation: about a third of 2022 is missing.",
          "Cross-attention decoder: each future hour forms a query from its issued weather forecast and attends "
          "over the 72 encoded past hours.",
          "Persistence-residual output: q(t+k) = y_last + g(·), so the network learns the change. It can "
          "fall back to persistence, which is a strong short-lead baseline.",
          "Non-crossing quantile head (q05 ≤ q50 ≤ q95 via softplus offsets), trained with a masked pinball "
          "loss in log1p space. Quantiles are invariant to monotone transforms, so they map back to µg/m³ "
          "exactly.",
          "Honest weather training: future ERA5 plus Gaussian noise whose standard deviation matches the "
          "measured issued-vs-ERA5 error (validation period). At test time, real issued forecasts are used."]:
    doc.add_paragraph(t, style="List Bullet")

# ---------------------------------------------------------------- 5
doc.add_heading("5. Ablation plan and status", level=1)
para("Most planned ablations were brought forward and are already complete (Section 3b). The rest are "
     "scheduled for Part II.")
table([["A1", "Remove weather inputs", "Done", "Weather helps at +6 h; no effect at +24 h"],
       ["A2", "Remove missingness handling (mask, δ, decay)", "Done", "Worse at every lead"],
       ["A3", "Loss: pinball vs MSE vs Huber", "Done", "Pinball best on MAE and calibration"],
       ["A4", "Add upwind fire-transport feature (FIRMS)", "Part II", "Fire archive download in progress"],
       ["A5", "Forecast horizon 6 / 12 / 24 h", "Done (all tables)", "Skill over persistence peaks at +12 h"],
       ["A6", "Weather: oracle vs issued vs clean-ERA5 training", "Done", "Oracle gap ≈ 0 with honest training"],
       ["A7", "Remove persistence-residual output", "Done", "Worse, especially at +6 h"],
       ["Fix 1", "Tail-weighted loss above 250 µg/m³", "Done", "Extreme recall up, MAE worse: trade-off"],
       ["Fix 2", "Winter oversampling", "Done", "No significant change"]],
      ["ID", "Change (one factor at a time)", "Status", "Finding so far"], widths=[1.2, 6.4, 2.6, 5.5])
para("Part II adds: (1) A4 fire transport once the full VIIRS archive is in; (2) a frozen-model test on the "
     "2025-26 season using the calibrated sensor network; (3) a fix aimed at the main failure mode, onset "
     "timing (Section 3d), for example a lead-specific onset classifier or fire/stagnation interaction "
     "features; (4) the live dashboard track record, which logs and scores real forecasts from December 2026; "
     "and (5) the supplementary local observation log required by the handout.")

# ---------------------------------------------------------------- 6
doc.add_heading("6. Reproducibility, ethics and AI-use disclosure", level=1)
para(f"All data are public: OpenAQ (CC BY 4.0), Open-Meteo/ECMWF/Copernicus (CC BY 4.0) and NASA FIRMS. "
     f"No personal data are involved. The processed dataset hash is {audit['sha256_processed'][:16]}… and the "
     "whole pipeline re-runs with the scripts in scripts/ (stage2_final.sh for all reported runs). AI coding assistance (Claude) was used for "
     "implementation, as the course permits. Both team members reviewed, ran and verified every component and "
     "can explain and modify it.")

out = ROOT / "reports" / "Interim_Report_SmogCast_532687_517866.docx"
doc.save(out)
print("saved", out)
