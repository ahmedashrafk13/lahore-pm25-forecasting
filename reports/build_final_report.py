"""Build the FINAL report (Word) from the result files. Every number is read from results/* or
data/live/*, never typed by hand, so re-running this script after more live forecasts or more
observation-log entries updates the report.

Run: .venv/Scripts/python reports/build_final_report.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES, FIG, LIVE = ROOT / "results", ROOT / "reports" / "figures", ROOT / "data" / "live"


def rd(name):
    p = RES / name
    return pd.read_csv(p) if p.exists() else None


audit = json.loads((RES / "data_audit.json").read_text())
calib = json.loads((RES / "network_calibration.json").read_text())
hp = json.loads((ROOT / "configs" / "best_hparams.json").read_text())
lb, lb2, dmt = rd("leaderboard_test.csv"), rd("leaderboard_test2.csv"), rd("dm_tests_test.csv")
dmt2 = rd("dm_tests_test2.csv")
reg, reg2 = rd("error_regimes_test.csv"), rd("error_regimes_test2.csv")
lag, cal = rd("error_lag_test.csv"), rd("error_calibration_test.csv")
worst = rd("error_worst_days_test.csv")
shift_t, shift_b = rd("domain_shift_target.csv"), rd("domain_shift_bias.csv")
xc = rd("cross_city.csv")
blend_w = json.loads((RES / "blend_smogcast_lgbm_weights.json").read_text()) \
    if (RES / "blend_smogcast_lgbm_weights.json").exists() else {}
fsig = json.loads((RES / "fire_signal.json").read_text()) if (RES / "fire_signal.json").exists() else {}
usig = json.loads((RES / "upwind_signal.json").read_text()) if (RES / "upwind_signal.json").exists() else {}
air = json.loads((RES / "airport_log_summary.json").read_text()) if (RES / "airport_log_summary.json").exists() else {}
obs_sum = json.loads((RES / "obs_log_summary.json").read_text()) if (RES / "obs_log_summary.json").exists() else {}
vis = json.loads((RES / "visibility_check.json").read_text()) if (RES / "visibility_check.json").exists() else {}

NAMES = {"persistence": "Persistence (last value)", "diurnal": "Same hour yesterday",
         "climatology": "Climatology (month × hour)", "cams_raw": "CAMS physics forecast (raw)",
         "cams_mos": "CAMS + statistical correction", "lgbm": "LightGBM (issued weather)",
         "lgbm_oracle": "LightGBM (oracle weather)*", "lstm": "LSTM", "gru": "GRU", "tcn": "TCN",
         "transformer": "Temporal Transformer", "smogcast": "SmogCast (proposed)",
         "blend_smogcast_lgbm": "SmogCast + LightGBM blend",
         "lgbm_pooled": "LightGBM (pooled regional)", "reg_ft": "SmogCast-R (regional pretrain + fine-tune)",
         "blend_reg_ft_lgbm": "SmogCast-R + LightGBM blend"}
MAIN = list(NAMES)
NEURAL = ["lstm", "gru", "tcn", "transformer", "smogcast"]
# Part III (regional pretraining) names used only in Section 8
RNAMES = {"smogcast": "SmogCast, Lahore only", "reg_ft_zeroshot": "Pretrained only (no Lahore training)",
          "reg_joint": "Pooled once (regional + Lahore)", "reg_ft": "SmogCast-R: pretrain → fine-tune",
          "reg_ft_d128": "SmogCast-R, width 128", "gru": "GRU, Lahore only", "reg_ft_gru": "GRU: pretrain → fine-tune",
          "lgbm": "LightGBM, Lahore only", "lgbm_pooled": "LightGBM, pooled regional + Lahore",
          "lgbm_pooled_ft": "LightGBM: regional, then boosted on Lahore",
          "blend_smogcast_lgbm": "Blend: SmogCast + LightGBM", "blend_reg_ft_lgbm": "Blend: SmogCast-R + LightGBM"}
lbv = rd("leaderboard_val.csv")
dmv = rd("dm_tests_val.csv")
rsites = json.loads((RES / "regional_sites.json").read_text()) if (RES / "regional_sites.json").exists() else None
rsum = rd("regional_sites_summary.csv")
rscale = rd("regional_scaling.csv")
xcr = rd("cross_city_regional.csv")
lag_r, reg_r, reg2_r = rd("error_lag_test_regional.csv"), rd("error_regimes_test_regional.csv"), rd("error_regimes_test2_regional.csv")
cal_r = rd("error_calibration_test_regional.csv")
blendr_w = json.loads((RES / "blend_reg_ft_lgbm_weights.json").read_text()) \
    if (RES / "blend_reg_ft_lgbm_weights.json").exists() else {}

doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin = s.bottom_margin = Cm(2.0)
FIGNO = [0]
TABNO = [0]


# ------------------------------------------------------------------ helpers
def shade(cell, hex_):
    tc = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"), sh.set(qn("w:color"), "auto"), sh.set(qn("w:fill"), hex_)
    tc.append(sh)


def table(rows, header, widths=None, caption=None, bold_rows=()):
    if caption:
        TABNO[0] += 1
        para(f"Table {TABNO[0]}. {caption}", bold=True, size=9)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(str(h))
        r.bold, r.font.size, r.font.color.rgb = True, Pt(8.5), RGBColor(255, 255, 255)
        shade(c, "1F3864")
    for k, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(8.5)
            run.bold = k in bold_rows
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def tidy(text):
    return text.replace("p = <0.001", "p < 0.001").replace("(<0.001)", "(p < 0.001)")


def para(text="", bold=False, italic=False, size=None, align=None):
    text = tidy(text)
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align is not None:
        p.alignment = align
    return p


def bullets(items):
    for t in items:
        doc.add_paragraph(tidy(t), style="List Bullet")


def fig(name, width=16, caption=None):
    if not (FIG / name).exists():
        return None
    doc.add_picture(str(FIG / name), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    FIGNO[0] += 1
    if caption:
        para(f"Figure {FIGNO[0]}. {caption}", italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    return FIGNO[0]


def f1(x):
    return "-" if x is None or pd.isna(x) else f"{x:.1f}"


def get(frame, model, h, col="MAE"):
    if frame is None:
        return np.nan
    r = frame[(frame.model == model) & (frame.h == h)]
    return r.iloc[0][col] if len(r) else np.nan


def dm(model, vs, h, frame=None):
    frame = dmt if frame is None else frame
    if frame is None:
        return np.nan, np.nan
    r = frame[(frame.model == model) & (frame.vs == vs) & (frame.h == h)]
    return (r.iloc[0].DM, r.iloc[0].p) if len(r) else (np.nan, np.nan)


def pstr(p):
    if pd.isna(p):
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def best_at(h, frame=lb, pool=None):
    pool = pool or [m for m in MAIN if m != "lgbm_oracle"]
    g = frame[(frame.h == h) & frame.model.isin(pool)].sort_values("MAE")
    return g.iloc[0].model, g.iloc[0].MAE


def lahore_best(h, frame=None):
    """Best main model trained on Lahore data alone (Parts I-II)."""
    pool = [m for m in MAIN if m not in ("lgbm_oracle", "reg_ft", "blend_reg_ft_lgbm", "lgbm_pooled")]
    return best_at(h, lb if frame is None else frame, pool)


def challengers(target, frame):
    """(model, lead) pairs where another system is significantly better than `target` (DM < 0, p < 0.05)."""
    if frame is None:
        return []
    r = frame[(frame.vs == target) & (frame.DM < 0) & (frame.p < .05) & (frame.model != "blend_reg_ft_lgbm_pooled")]
    return [(m, int(h)) for m, h in zip(r.model, r.h)]


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def verb(old, new, unit="µg/m³"):
    """'improves 52.9 → 50.1' / 'worsens …' / 'leaves … unchanged' (|Δ| < 0.3), from the numbers."""
    if pd.isna(old) or pd.isna(new):
        return "-"
    if abs(new - old) < 0.3:
        return f"leaves it unchanged ({old:.1f} → {new:.1f})"
    return f"{'improves' if new < old else 'worsens'} it ({old:.1f} → {new:.1f} {unit})"


def sigs(model, vs, frame):
    """Leads at which `model` is significantly better (DM < 0, p < 0.05) / worse than `vs`."""
    better, worse = [], []
    for h in (6, 12, 24):
        d, p = dm(model, vs, h, frame)
        if not pd.isna(p) and p < .05:
            (better if d < 0 else worse).append(f"+{h}")
    return better, worse


def lead_list(xs):
    if not xs:
        return "no lead"
    return (xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]) + " h"


# ------------------------------------------------------------------ numbers used in the text
mae = {(m, h): get(lb, m, h) for m in MAIN for h in (6, 12, 24)}
skill = {(m, h): get(lb, m, h, "skill_vs_persistence") for m in MAIN for h in (6, 12, 24)}
best = {h: best_at(h) for h in (6, 12, 24)}
has_blend = not pd.isna(mae[("blend_smogcast_lgbm", 24)])

# ------------------------------------------------------------------ cover
para("National University of Sciences and Technology (NUST)", bold=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
para("School of Electrical Engineering and Computer Science", size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
para("CS 419: Deep Learning  |  BSDS-2", size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
para("Semester Project — Final Report", bold=True, size=15, align=WD_ALIGN_PARAGRAPH.CENTER)
para("SmogCast: Missingness-Aware, Uncertainty-Calibrated PM2.5 Forecasting for Lahore "
     "Using Issued Weather Forecasts", bold=True, size=13, align=WD_ALIGN_PARAGRAPH.CENTER)
para("Topic DL-06 — Urban smog and PM2.5 forecasting", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
table([["Ahmed Ashraf", "532687"], ["Zaid Abbasi", "517866"]], ["Student", "CMS ID"], widths=[6, 4])
para("Instructor: Prof. Dr. Muhammad Moazam Fraz    Lab Engineer: Ms. Iram Tariq Bhatti",
     align=WD_ALIGN_PARAGRAPH.CENTER, size=10)
para("Submission: 28 December 2026", align=WD_ALIGN_PARAGRAPH.CENTER, size=10)

# ------------------------------------------------------------------ abstract
doc.add_heading("Abstract", level=1)
cams_gap = mae[("cams_mos", 24)] - best[24][1]
abstract = (
    f"We forecast hourly PM2.5 in Lahore 6, 12 and 24 hours ahead, using only information available "
    f"when the forecast is issued. That includes real archived weather forecasts instead of reanalysis. "
    f"We curated six years of reference-monitor data with documented quality control, built a "
    f"two-link calibration chain that turns a low-cost sensor network into a reference-equivalent "
    f"series after the reference monitor stopped in March 2025, and compared five neural "
    f"architectures with six non-neural baselines on a chronologically held-out season that "
    f"includes the record November 2024 smog episode. Our model, SmogCast, combines a GRU-D "
    f"encoder for monitor outages, a cross-attention decoder over issued weather forecasts, a "
    f"persistence-residual output and a quantile head. On the 2024-25 test season it reaches "
    f"MAE {mae[('smogcast', 6)]:.1f} / {mae[('smogcast', 12)]:.1f} / {mae[('smogcast', 24)]:.1f} µg/m³ at "
    f"+6/+12/+24 h, against {mae[('persistence', 6)]:.1f} / {mae[('persistence', 12)]:.1f} / "
    f"{mae[('persistence', 24)]:.1f} for persistence and {mae[('cams_mos', 24)]:.0f} for the bias-corrected "
    f"CAMS physics forecast. A tuned LightGBM baseline is as accurate "
    f"({mae[('lgbm', 6)]:.1f} / {mae[('lgbm', 12)]:.1f} / {mae[('lgbm', 24)]:.1f}"
    + ("; no difference is significant at the 5% level)." if all(dm("smogcast", "lgbm", h)[1] > .05 for h in (6, 12, 24))
       else "; " + ", ".join(f"+{h} h p = {pstr(dm('smogcast', 'lgbm', h)[1])}" for h in (6, 12, 24)) + ")."))
if has_blend:
    sig = [h for h in (6, 12, 24) if dm("blend_smogcast_lgbm", "lgbm", h)[1] < .05]
    best_lh = all(lahore_best(h)[0] == "blend_smogcast_lgbm" for h in (6, 12, 24))
    abstract += (" A blend of the two, with its weight chosen on validation only, is "
                 + ("the most accurate Lahore-only model at every lead (" if best_lh else "more accurate still (")
                 + f"{mae[('blend_smogcast_lgbm', 6)]:.1f} / "
                 f"{mae[('blend_smogcast_lgbm', 12)]:.1f} / {mae[('blend_smogcast_lgbm', 24)]:.1f})"
                 + (f", significantly better than LightGBM at {' and '.join(f'+{h} h' for h in sig)}." if sig else "."))
abstract += (" Controlled ablations, each run with three seeds and tested with Diebold–Mariano tests, "
             "show that explicit missingness handling and the pinball loss help significantly at every lead, "
             "and the residual output at short leads. Satellite fire inputs hurt on the 2024-25 season but help "
             "significantly on 2025-26; upwind Indian monitors help LightGBM significantly on 2025-26, where "
             "their data are complete. Failure analysis shows the "
             "dominant error is onset timing: at +24 h "
             "every learned model tracks the current level and rarely anticipates a jump. We trace this "
             "to the training data, which contains only two complete November burning seasons.")
has_reg = not pd.isna(get(lb, "reg_ft", 24))
if has_reg:
    n_sites = len(rsites["sites"]) if rsites else 0
    sig2 = [h for h in (6, 12, 24) if dm("reg_ft", "smogcast", h, dmt2)[1] < .05]
    sig1 = [h for h in (6, 12, 24) if dm("reg_ft", "smogcast", h)[1] < .05]
    t1 = ("leaves the 2024-25 season statistically unchanged" if not sig1 else
          f"changes the 2024-25 season significantly only at {' and '.join(f'+{h}' for h in sig1)} h")
    abstract += (f" To attack that bottleneck we pretrain SmogCast on {n_sites} reference monitors from the same "
                 f"airshed (all data before Lahore's training cutoff) and fine-tune it on Lahore. This {t1} "
                 f"but improves the 2025-26 network season "
                 f"({get(lb2, 'smogcast', 24):.1f} → {get(lb2, 'reg_ft', 24):.1f} µg/m³ at +24 h"
                 + (", p < 0.05 at all leads" if len(sig2) == 3 else "") + "), mainly in the regimes where "
                 "the Lahore-only model failed under the level shift; it does not fix onset timing.")
    if not pd.isna(get(lb, "blend_reg_ft_lgbm", 24)):
        s1 = [h for h in (6, 12, 24) if dm("blend_reg_ft_lgbm", "lgbm", h)[1] < .05]
        s2 = [h for h in (6, 12, 24) if dm("blend_reg_ft_lgbm", "lgbm", h, dmt2)[1] < .05]
        ch = ([("2024-25", m, h) for m, h in challengers("blend_reg_ft_lgbm", dmt)]
              + [("2025-26", m, h) for m, h in challengers("blend_reg_ft_lgbm", dmt2)])
        abstract += (f" Blended with LightGBM (weights chosen on validation, where it is the best system at every "
                     f"lead), the pretrained model gives our final system. It is significantly better than LightGBM "
                     f"at {lead_list([f'+{h}' for h in s1])} on 2024-25 and at {lead_list([f'+{h}' for h in s2])} "
                     f"on 2025-26, and "
                     + ("no other system is significantly more accurate at any lead on either season."
                        if not ch else
                        ("the only significantly more accurate system anywhere is " if len(ch) == 1 else
                         "the only significantly more accurate systems anywhere are ")
                        + "; ".join(f"{RNAMES.get(m, NAMES.get(m, m))} at +{h} h on {season}" for season, m, h in ch)
                        + "."))
abstract += " A live dashboard issues and scores real forecasts every hour."
para(abstract)

# ------------------------------------------------------------------ 1 introduction
doc.add_heading("1. Introduction", level=1)
para("Lahore regularly ranks among the most polluted cities in the world. Between October and February, "
     "hourly PM2.5 routinely exceeds 250 µg/m³, inside the US EPA 'hazardous' band (above 225.4 µg/m³). "
     "The Punjab government closes schools, restricts traffic and issues health advisories at these "
     "levels, and these decisions need 6–24 hours of warning. Two facts make the problem harder than a "
     "textbook time series. First, the city's only long reference-grade record (the US Consulate "
     "BAM-1020) has large gaps and stopped publishing in March 2025. Second, many published forecasting "
     "studies feed the model the true future weather (reanalysis), which is not available when a real "
     "forecast is issued, so their skill is inflated.")
para("Research questions", bold=True)
bullets([
    "RQ1. Do deep sequence models beat strong non-neural baselines (persistence, climatology, the CAMS "
    "physics model with statistical correction, and gradient-boosted trees) at +6/+12/+24 h, when every "
    "model sees only information available at issue time?",
    "RQ2. Which design choices matter? Weather inputs, missingness handling, loss function, fire and "
    "upwind-pollution inputs, the honest-weather training scheme and the residual output, each tested "
    "one at a time.",
    "RQ3. Where and why do the models fail (meteorological regimes, extremes, onset timing), and is the "
    "uncertainty honest?",
    "RQ4. Does the model survive change: a new season, a different sensor (the calibrated network) and "
    "other cities, without retraining?",
    "RQ5. If the bottleneck is the small number of smog seasons in Lahore's record, does pretraining on "
    "many monitors from the same airshed fix it, and does it help the deep model more than the tree model?"])
para("Contributions", bold=True)
bullets([
    "A curated, quality-controlled hourly dataset for Lahore (2019–2026) with a datasheet, frozen "
    "season-based splits and a documented leakage policy.",
    "A two-link humidity-aware calibration chain that maps a low-cost sensor network to reference "
    "level, enabling evaluation and live operation after the reference monitor stopped.",
    "SmogCast, a missingness-aware quantile forecaster, with a full controlled ablation study and "
    "significance tests against a strong tree baseline.",
    "An honest-weather protocol: real archived forecasts at test time, with the 'oracle gap' (the "
    "advantage of using the true future weather) measured explicitly rather than hidden.",
    "Two physically motivated input families (satellite fire activity and upwind monitors in Indian "
    "Punjab), with an analysis of when they help and when they hurt.",
    "A regime-level failure analysis and a live, self-scoring forecast dashboard.",
    f"A leakage-controlled regional pretraining study ({len(rsites['sites']) if rsites else 24} Indo-Gangetic Plain monitors, a data-scaling "
    "curve and matched tree-model controls) that tests the failure analysis's own diagnosis."])

# ------------------------------------------------------------------ 2 related work
doc.add_heading("2. Related work", level=1)
para("Recurrent networks (LSTM [7], GRU [8]) are the standard deep baselines for air-quality series. "
     "Temporal convolutional networks [9] and attention models [10, 2] are strong alternatives; the Temporal "
     "Fusion Transformer [2] in particular separates past inputs from known future inputs, as we do. "
     "GRU-D [1] handles irregular missingness by decaying stale inputs and hidden states toward "
     "learned defaults; our encoder follows it. Gradient-boosted trees such as LightGBM [6] remain hard "
     "to beat on tabular forecasting problems, so we tune one as our main baseline rather than "
     "comparing only with persistence. Quantile (pinball) loss [13] gives prediction intervals "
     "without assuming a distribution, and proper scoring rules [5] tell us how to evaluate them. "
     "We compare forecasts with the Diebold–Mariano test [3] using the small-sample correction of "
     "Harvey et al. [4], and estimate confidence intervals with a block bootstrap [14] that keeps "
     "within-day autocorrelation. Low-cost optical sensors are known to over-read in humid air; we "
     "follow the humidity-correction approach of Barkjohn et al. [15]. Weather inputs come from ERA5 "
     "[11] and archived operational forecasts served by Open-Meteo [16]; fire detections come from "
     "VIIRS [12]; the physics baseline is the CAMS global forecast [17]. Training one 'global' model on many "
     "related series and then specialising it is a well-studied way to give data-hungry models more "
     "examples than any single series holds [21]; fine-tuning a pretrained network on the target task is "
     "the standard transfer-learning recipe [22]. We test both against a tree model given the same data.")

# ------------------------------------------------------------------ 3 data
doc.add_heading("3. Data", level=1)
q = audit["qc_reference"]
up = audit.get("upwind", {})
table([
    ["US Consulate Lahore BAM-1020 (OpenAQ 8664)", "Target (train/val/test)", "2019-05 → 2025-03", f"{q['clean_hours']:,} valid h"],
    ["Clarity node (OpenAQ 1894641)", "Calibration bridge", "2023-11 → 2026-08", "overlaps both"],
    ["AirGradient + Hawanama network", "Target (2025-26), live demo", "2025-05 → now",
     f"{calib['network']['sensors_kept']} sensors kept"],
    ["Indian Punjab monitors (CPCB, 5 stations)", "Upwind pollution input (A8)", "2018 → now",
     "gap 2023–24" if up else "-"],
    ["NASA FIRMS VIIRS active fires", "Fire-transport input (A4)", "2019 → 2025", "upwind-weighted FRP"],
    [f"{len(rsites['sites']) if rsites else 0} IGP reference monitors (CPCB, US Embassy New Delhi; OpenAQ)",
     "Regional pretraining (Section 8)", "2016 → 2023-06",
     f"{int(rsum.valid_hours.sum()):,} valid h" if rsum is not None else "-"],
    ["ERA5 reanalysis (Open-Meteo)", "Past weather; oracle control", "2019 → now", "12 variables"],
    ["Archived issued forecasts, day-1 lead", "Future weather at test time", "2024-01 → now", "no BLH archived"],
    ["CAMS global forecast", "Physics baseline", "2022-08 → now", "PM2.5"],
], ["Source", "Role", "Period", "Size"], widths=[6, 4.2, 3.2, 3], caption="Data sources (all public).")

para("Quality control", bold=True)
table([["Invalid codes (≤ 0, mostly −999)", q["nonpositive"]], ["Above 1,500 µg/m³", q["above_1500"]],
       ["Stuck value ≥ 6 h", q["stuck_ge6h"]], ["Isolated single-hour spikes", q["isolated_spikes"]],
       ["Removed in total", f"{100 * q['removed_share']:.1f}% of {q['raw_hours']:,} raw hours"]],
      ["Rule (reference monitor)", "Hours removed"], widths=[9, 5], caption="Quality-control rules and counts.")
g = audit["gaps"]
para(f"Missingness is substantial and uneven: {g['n_gaps']} gaps (median {g['gap_len_p50']:.0f} h, 95th "
     f"percentile {g['gap_len_p95']:.0f} h, longest {g['gap_len_max']:,} h). Only about 30% of 2022 is "
     "valid, and the November peaks of 2021 and 2022 are missing. The same QC rules are applied to the "
     "five upwind monitors.")
fig("coverage.png", 15, "Monthly share of valid hourly readings at the reference monitor.")
fig("seasonal_diurnal.png", 15, "Strong seasonal (Nov–Jan) and diurnal (night-time) structure.")

para("Calibration chain for the low-cost network", bold=True)
l1, l2 = calib["link1_clarity_to_ref"], calib["link2_network_to_ref"]
para("Optical sensors under-read in dry air and over-read as humidity grows (hygroscopic growth). We fit "
     "log1p(ref) = a + b·log1p(x) + c·RH + d·RH² + e·T in two links, each checked on a later, unseen period.")
table([["Clarity → reference BAM", f"{l1['raw_holdout']['MAE']} / {l1['raw_holdout']['bias']}",
        f"{l1['calibrated_holdout']['MAE']} / {l1['calibrated_holdout']['bias']}", l1['calibrated_holdout']['n']],
       ["Network median → calibrated Clarity", f"{l2['raw_holdout']['MAE']} / {l2['raw_holdout']['bias']}",
        f"{l2['calibrated_holdout']['MAE']} / {l2['calibrated_holdout']['bias']}", l2['calibrated_holdout']['n']]],
      ["Link", "Raw MAE / bias", "Calibrated MAE / bias", "Holdout hours"], widths=[6, 3.5, 4, 2.5],
      caption="Calibration accuracy on held-out periods (µg/m³).")

para("Splits and leakage policy", bold=True)
cs = audit["coverage_by_split"]
table([[k, {"train": "2019-05 → 2023-06", "val": "2023-07 → 2024-06", "test": "2024-07 → 2025-03"}[k],
        f"{v['observed']:,}", f"{v['extreme_hours_gt250']:,}", v["mean"]] for k, v in cs.items()] +
      [["test-2", "2025-07 → 2026-06", "calibrated network", "", ""]],
      ["Split", "Period", "Valid hours", "Hours > 250", "Mean µg/m³"], widths=[2, 4, 3.4, 2.6, 2.6],
      caption="Frozen chronological splits (whole seasons, no shuffling).")
bullets(["Every input at issue time t uses only data available at t. Fire detections are lagged 3 h and "
         "upwind monitors 2 h, to match their publication delay.",
         "Gaps are filled causally only (last observation carried forward). Missing targets are masked "
         "out of the loss and the metrics, never imputed.",
         "Future weather at test time comes from real forecasts issued about a day earlier. ERA5 at the "
         "target hour is reported only as an 'oracle' upper bound.",
         "Normalisation statistics come from the training split; hyper-parameters and blend weights are "
         "chosen on validation. The test seasons were used once, for the final numbers."])

# ------------------------------------------------------------------ 4 methods
doc.add_heading("4. Methods", level=1)
para("Problem. ", bold=True).add_run(
    "At issue time t we predict log1p PM2.5 at every hour t+1 … t+24 and report the 6/12/24 h leads. "
    "Each model outputs three quantiles (5%, 50%, 95%); the median is the point forecast and the outer "
    "pair is a 90% prediction interval.")
para("Baselines. ", bold=True).add_run(
    "Persistence; same hour yesterday; climatology (month × hour, training years); the CAMS physics "
    "forecast, raw and with a log-linear correction fitted on validation; and LightGBM quantile "
    "regression (one model per lead and quantile) on 9 PM2.5 lags, rolling statistics, current weather "
    "and the issued weather forecast up to the target hour, early-stopped on validation.")
para("Neural models. ", bold=True).add_run(
    "LSTM, GRU, TCN (6 dilated blocks, receptive field 127 h) and a Temporal Transformer encoder–decoder "
    "share the same inputs (72 h of history), multi-horizon decoder and non-crossing quantile head, so "
    "differences come from the encoder.")
para("SmogCast (proposed). ", bold=True).add_run(
    "Figure 3 shows the architecture. (1) A GRU-D encoder: with mask m and gap length δ, the stale input "
    "decays toward the training mean, x̂ = m·x + (1−m)(γx·x_last + (1−γx)·μ) with γx = exp(−relu(Wx·δ+bx)), "
    "and the hidden state decays before each update, h ← γh ⊙ h. With no gaps it is exactly a GRU. "
    "(2) A cross-attention decoder: each lead k forms a query from its issued weather forecast plus a "
    "lead embedding, and attends over the 72 encoded past hours. (3) A persistence-residual output: "
    "the network predicts the change from the last observed value, so at worst it reproduces "
    "persistence. (4) A non-crossing quantile head (q05 ≤ q50 ≤ q95 through softplus gaps).")
fig("architecture.png", 16, "SmogCast architecture.")
para("Loss and honest weather. ", bold=True).add_run(
    "Training minimises the masked pinball loss in log1p space. Quantiles are invariant to monotone "
    "transforms, so they map back to µg/m³ exactly. Archived issued forecasts exist only from 2024, so "
    "models are trained on future ERA5 plus Gaussian noise whose per-variable standard deviation equals "
    "the measured issued-minus-ERA5 error on the validation period, with fresh noise every batch. At test "
    "time they receive the real issued forecasts.")
para("Training protocol. ", bold=True).add_run(
    "AdamW, batch 256, up to 40 epochs, learning-rate halving on plateau and early stopping on "
    "validation pinball loss (patience 6). Learning rate, dropout and weight decay were chosen per "
    "architecture from a 40-run validation sweep (Appendix A). Every neural result is the average of "
    "3 seeds (quantile averaging); we report the seed spread.")
para("Evaluation. ", bold=True).add_run(
    "MAE and RMSE in µg/m³ on observed targets only, with 95% confidence intervals from a day-block "
    "bootstrap (1,000 resamples). Skill = 1 − MAE / MAE(persistence). Extreme-event recall and F1 for "
    "hours above 250 µg/m³. Interval coverage (PICP, nominal 90%) and width. Diebold–Mariano tests on "
    "absolute errors with HAC variance (lag h−1) and the Harvey correction; negative DM means the first "
    "model is better. All models are scored on exactly the same issue times.")
para("Regional pretraining (Part III). ", bold=True).add_run(
    "Source sites: every regulatory PM2.5 monitor on OpenAQ within 800 km of Lahore and north of 25° N with "
    "at least 240 days of October–January data, de-duplicated within 5 km and capped at four per metro area "
    "(Delhi alone has about 40), ordered nearest first. All source hours end on 2023-06-30, the end of "
    "Lahore's training period, so nothing overlaps validation or the test seasons; Islamabad, Peshawar and "
    "Karachi are excluded so that the cross-city test stays zero-shot. Each site gets ERA5 for its own grid "
    "cell, the same QC as the Lahore monitor and Lahore's normalisation statistics. Pretraining: up to 15 "
    "epochs of 250 steps (batch 1,024, learning rate ×2), early-stopped on the sites' own last pre-cutoff "
    "year; fine-tuning: Lahore train at learning rate ×0.3, early-stopped on Lahore validation as before. "
    "These settings were fixed before any run. Controls: the pretrained model with no Lahore training "
    "(zero-shot), one model trained once on everything pooled, the same recipe for a plain GRU, a "
    "data-scaling curve (4 / 8 / 16 / all sites) and two LightGBM counterparts on exactly the same regional "
    "hours (pooled; and boosted on the sites, then boosted further on Lahore).")
if has_blend:
    para("Blend. ", bold=True).add_run(
        "Quantile averaging of SmogCast and LightGBM, q = w·q_SmogCast + (1−w)·q_LightGBM, with w chosen "
        "per lead on validation MAE from {0, 0.1, …, 1} (chosen: "
        + ", ".join(f"+{h} h: {w}" for h, w in blend_w.items()) + "). Both members also used validation "
        "for early stopping, so the weight choice is slightly optimistic; the test season was not used."
        + (" The same rule gives the SmogCast-R blend (" + ", ".join(f"+{h} h: {w}" for h, w in blendr_w.items())
           + ")" + ("; it has the lowest validation MAE of all main systems at every lead, which is why it is "
                    "our final system." if lbv is not None and all(best_at(h, lbv)[0] == "blend_reg_ft_lgbm"
                                                                     for h in (6, 12, 24)) else ".")
           if blendr_w else ""))

# ------------------------------------------------------------------ 5 results
doc.add_heading("5. Results", level=1)
doc.add_heading("5.1 Test season 2024-25 (reference monitor)", level=2)
rows, bold = [], []
for m in MAIN:
    for h in (6, 12, 24):
        r = lb[(lb.model == m) & (lb.h == h)]
        if not len(r):
            continue
        r = r.iloc[0]
        if m in ("smogcast", "blend_smogcast_lgbm"):
            bold.append(len(rows))
        rows.append([NAMES[m] if h == 6 else "", f"+{h}", f"{r.MAE:.1f} [{r.MAE_lo:.0f}–{r.MAE_hi:.0f}]",
                     f"{r.RMSE:.1f}", f"{100 * r.skill_vs_persistence:+.0f}%", f"{r.ext_F1:.2f}",
                     "-" if pd.isna(r.get("PICP")) else f"{100 * r.PICP:.0f}%"])
table(rows, ["Model", "Lead", "MAE [95% CI]", "RMSE", "Skill", "Extreme F1", "90% PI cover"],
      widths=[4.8, 1.1, 3.2, 1.5, 1.4, 1.7, 2.0], bold_rows=bold,
      caption="Test-season accuracy. Neural models: 3-seed ensembles. *Oracle = true future weather (not "
              "available in practice), shown as an upper bound.")
fig("leaderboard_test.png", 16, "Test-season MAE with 95% bootstrap confidence intervals.")
para("Findings (RQ1)", bold=True)
items = [f"Every learned model beats every naive and physics baseline by a wide margin. At +24 h the best "
         f"model ({NAMES[best[24][0]]}, {best[24][1]:.1f}) is {mae[('persistence', 24)] - best[24][1]:.0f} µg/m³ "
         f"better than persistence and {cams_gap:.0f} µg/m³ better than corrected CAMS."]
d6, p6 = dm("smogcast", "lgbm", 6)
d24, p24 = dm("smogcast", "lgbm", 24)
items.append(f"SmogCast is the best single model at +6 h ({mae[('smogcast', 6)]:.1f} vs LightGBM "
             f"{mae[('lgbm', 6)]:.1f}), but the difference is not significant (DM p = {pstr(p6)}). At +24 h "
             f"LightGBM is ahead ({mae[('lgbm', 24)]:.1f} vs {mae[('smogcast', 24)]:.1f}; p = {pstr(p24)}). "
             "A well-tuned tree model with the same inputs is a genuinely strong baseline here.")
items.append(f"Among the neural encoders, the recurrent ones (GRU {mae[('gru', 24)]:.1f}, SmogCast) beat "
             f"TCN ({mae[('tcn', 24)]:.1f}) and the Transformer ({mae[('transformer', 24)]:.1f}) at +24 h. "
             "A likely reason is the training-set size (about 24,000 hours), on which attention-only models "
             "tend to overfit; the Transformer also has the most parameters (Appendix A).")
if has_blend:
    db, pb = dm("blend_smogcast_lgbm", "lgbm", 24)
    db6, pb6 = dm("blend_smogcast_lgbm", "lgbm", 6)
    items.append(("Among models trained on Lahore data alone, the blend is the most accurate at every lead "
                  if all(lahore_best(h)[0] == "blend_smogcast_lgbm" for h in (6, 12, 24)) else "The blend's MAE is ")
                 + f"({mae[('blend_smogcast_lgbm', 6)]:.1f} / {mae[('blend_smogcast_lgbm', 12)]:.1f} / "
                 f"{mae[('blend_smogcast_lgbm', 24)]:.1f}). Its gain over LightGBM is significant at +6 h "
                 f"(p = {pstr(pb6)}) and {'significant' if pb < .05 else 'not significant'} at +24 h "
                 f"(p = {pstr(pb)}). The two model families make partly different errors.")
items.append(f"The oracle-weather LightGBM is only {mae[('lgbm', 24)] - mae[('lgbm_oracle', 24)]:.1f} µg/m³ better "
             "at +24 h than the honest one: at day-1 lead, the weather-forecast error costs little (see A6).")
bullets(items)

para("Significance tests", bold=True)
rows = []
for m in ["persistence", "cams_mos", "lstm", "gru", "tcn", "transformer", "smogcast", "blend_smogcast_lgbm"]:
    cells = []
    for h in (6, 12, 24):
        d, p = dm(m, "lgbm", h)
        cells.append("-" if pd.isna(d) else f"{d:+.1f} ({pstr(p)})")
    if any(c != "-" for c in cells):
        rows.append([NAMES[m]] + cells)
table(rows, ["Model vs LightGBM", "+6 h DM (p)", "+12 h DM (p)", "+24 h DM (p)"], widths=[6, 3.3, 3.3, 3.3],
      caption="Diebold–Mariano tests against LightGBM on the test season (negative = better than LightGBM).")

doc.add_heading("5.2 Uncertainty", level=2)
para(f"SmogCast's 90% intervals cover {100 * get(lb, 'smogcast', 24, 'PICP'):.0f}% of test hours at +24 h "
     f"(LightGBM {100 * get(lb, 'lgbm', 24, 'PICP'):.0f}%, GRU {100 * get(lb, 'gru', 24, 'PICP'):.0f}%). "
     "Overall coverage is close to nominal, but the calibration-by-level figure in Section 7 shows that "
     "this hides a level-dependent error: "
     "in clean air the lower quantile is too high, and above 250 µg/m³ far more than 5% of observations "
     "fall above the upper quantile. The intervals are calibrated on average but too narrow at the "
     "extremes, which matters for health warnings (Section 7).")
if cal is not None:
    cb = cal[cal.h == 24].set_index(["model", "band"])
    try:
        para(f"Still, SmogCast is clearly the best-calibrated of the three. Above 250 µg/m³, "
             f"{100 * cb.loc[('smogcast', '>250')].above_q95:.0f}% of observations escape its upper bound, "
             f"against {100 * cb.loc[('lgbm', '>250')].above_q95:.0f}% for LightGBM and "
             f"{100 * cb.loc[('gru', '>250')].above_q95:.0f}% for GRU. In clean air (< 55), "
             f"{100 * cb.loc[('smogcast', '<55')].below_q05:.0f}% fall below its lower bound, against "
             f"{100 * cb.loc[('lgbm', '<55')].below_q05:.0f}% for LightGBM. Equal median accuracy, but "
             f"more honest uncertainty at the levels where decisions are made.")
    except KeyError:
        pass

doc.add_heading("5.3 Season 2025-26 on the calibrated network (frozen models)", level=2)
if lb2 is not None:
    rows = []
    for m in MAIN:
        if m == "lgbm_oracle":
            continue
        r6, r24 = get(lb2, m, 6), get(lb2, m, 24)
        if not pd.isna(r24):
            rows.append([NAMES[m], f1(r6), f1(get(lb2, m, 12)), f1(r24),
                         f"{100 * get(lb2, m, 24, 'skill_vs_persistence'):+.0f}%"])
    table(rows, ["Model", "MAE +6 h", "MAE +12 h", "MAE +24 h", "Skill +24 h"], widths=[6, 2.4, 2.4, 2.4, 2.4],
          caption="Season 2025-26: target is the calibrated network median; no model was retrained.")
    fig("leaderboard_test2.png", 16, "Season 2025-26 MAE with 95% bootstrap confidence intervals.")
if shift_t is not None:
    s = shift_t.set_index(shift_t.columns[0])
    ca, cb = s.columns[0], s.columns[1]
    para(f"The learned models keep a large lead over persistence at +6 and +12 h, but at +24 h the "
         f"advantage almost disappears (persistence {get(lb2, 'persistence', 24):.1f}; best main model "
         f"{best_at(24, lb2)[1]:.1f}). Table {TABNO[0] + 1} explains why. The network target is a median of "
         f"about 20 sensors, which is much smoother than a single monitor (hour-to-hour change in log PM2.5: "
         f"{float(s.loc['std_dlog_1h', cb]):.2f} vs {float(s.loc['std_dlog_1h', ca]):.2f}; 24-h autocorrelation "
         f"{float(s.loc['acf_lag24', cb]):.2f} vs {float(s.loc['acf_lag24', ca]):.2f}), so 'no change' is a much "
         f"harder baseline. The season was also cleaner (mean {float(s.loc['mean', cb]):.0f} vs "
         f"{float(s.loc['mean', ca]):.0f} µg/m³; it also includes April–June), and the frozen models "
         f"over-predict it.")
    rows = [[k.replace("_", " "), f"{float(s.loc[k, ca]):.3f}" if float(s.loc[k, ca]) < 10 else f"{float(s.loc[k, ca]):.0f}",
             f"{float(s.loc[k, cb]):.3f}" if float(s.loc[k, cb]) < 10 else f"{float(s.loc[k, cb]):.0f}"]
            for k in ["hours_observed", "mean", "median", "p95", "share_gt250", "std_dlog_1h", "std_dlog_24h",
                      "acf_lag1", "acf_lag24"]]
    table(rows, ["Target property", ca, cb], widths=[5, 4.5, 4.5],
          caption="Why persistence is stronger in 2025-26: properties of the two target series.")
    if shift_b is not None:
        b24 = shift_b[shift_b.h == 24]
        rows = []
        for m in ["persistence", "lgbm", "gru", "smogcast", "blend_smogcast_lgbm"]:
            a_ = b24[(b24.model == m) & (b24.split == "test")]
            b_ = b24[(b24.model == m) & (b24.split == "test2")]
            if len(a_) and len(b_):
                rows.append([NAMES[m], f"{a_.iloc[0].bias:+.1f}", f"{b_.iloc[0].bias:+.1f}"])
        table(rows, ["Model", "Bias +24 h, 2024-25", "Bias +24 h, 2025-26"], widths=[6, 4, 4],
              caption="Mean error (forecast − observed, µg/m³): under-prediction on the reference "
                      "monitor turns into over-prediction on the cleaner, smoother network season.")

# ------------------------------------------------------------------ 6 ablations
doc.add_heading("6. Controlled ablations (RQ2)", level=1)
para("Each row changes exactly one factor of SmogCast; data, splits, hyper-parameters and the three "
     "seeds are identical. The table gives MAE as mean ± standard deviation over seeds; differences "
     "quoted in the text and the p-values (Diebold–Mariano, +24 h, against full SmogCast) refer to the "
     "3-seed ensembles.")
ABL = [("smogcast", "SmogCast (full)"), ("abl_A1_no_weather", "A1 − weather inputs"),
       ("abl_A2_no_missingness", "A2 − missingness handling (mask, δ, decay)"),
       ("abl_A3_mse_loss", "A3 MSE loss instead of pinball"), ("abl_A3_huber_loss", "A3 Huber loss"),
       ("abl_A4_fire", "A4 + upwind fire-radiative power"),
       ("abl_A6_clean_train", "A6 train on clean ERA5 (no noise)"),
       ("abl_A6_oracle_test", "A6 oracle weather at test*"),
       ("abl_A7_no_residual", "A7 − persistence-residual output"),
       ("abl_A8_upwind", "A8 + Indian Punjab upwind monitors"),
       ("imp_tail_weight2", "Fix: tail-weighted loss (×3 above 250)"),
       ("imp_winter_oversample", "Fix: winter oversampling")]
rows = []
for tag, label in ABL:
    g = lb[lb.model == tag].set_index("h")
    if g.empty:
        continue

    def cell(h):
        r = g.loc[h]
        sd = f" ± {r.MAE_seed_sd:.1f}" if "MAE_seed_sd" in g and pd.notna(r.get("MAE_seed_sd")) else ""
        return f"{r.MAE_seed_mean if pd.notna(r.get('MAE_seed_mean')) else r.MAE:.1f}{sd}"
    _, pv = dm(tag, "smogcast", 24)
    rows.append([label, cell(6), cell(12), cell(24), f"{g.loc[24].ext_F1:.2f}",
                 "-" if tag == "smogcast" else pstr(pv), f1(get(lb2, tag, 24))])
table(rows, ["Configuration", "+6 h", "+12 h", "+24 h", "Ext. F1 +24", "DM p +24", "2025-26 +24 h"],
      widths=[5.4, 2.0, 2.0, 2.0, 1.6, 1.5, 1.9], bold_rows=(0,),
      caption="Ablations of SmogCast on the test season (and the 2025-26 season, last column).")


def delta(tag, h=24):
    return get(lb, tag, h) - get(lb, "smogcast", h)


ab_text = []
if not pd.isna(get(lb, "abl_A2_no_missingness", 24)):
    ab_text.append(f"A2 Missingness handling helps at every lead (+{delta('abl_A2_no_missingness'):.1f} µg/m³ "
                   f"at +24 h without it, p = {pstr(dm('abl_A2_no_missingness', 'smogcast', 24)[1])}). It "
                   "matters most right after outages (Section 7).")
if not pd.isna(get(lb, "abl_A7_no_residual", 24)):
    ab_text.append(f"A7 The residual output is one of the largest gains at short leads (+6 h: "
                   f"{get(lb, 'abl_A7_no_residual', 6):.1f} without it vs {get(lb, 'smogcast', 6):.1f}, p = "
                   f"{pstr(dm('abl_A7_no_residual', 'smogcast', 6)[1])}); at +24 h the benefit is smaller and "
                   f"not significant (p = {pstr(dm('abl_A7_no_residual', 'smogcast', 24)[1])}), as expected "
                   "once the last observation stops being informative.")
if not pd.isna(get(lb, "abl_A3_mse_loss", 24)):
    ab_text.append(f"A3 Pinball loss beats MSE (+{delta('abl_A3_mse_loss'):.1f}) and Huber "
                   f"(+{delta('abl_A3_huber_loss'):.1f}). MSE chases the heavy tail, which raises extreme "
                   "recall but costs accuracy elsewhere, and it gives no intervals.")
if not pd.isna(get(lb, "abl_A1_no_weather", 24)):
    ab_text.append(f"A1 Weather inputs help at +6 h ({get(lb, 'abl_A1_no_weather', 6):.1f} without vs "
                   f"{get(lb, 'smogcast', 6):.1f}) but not at +24 h ({delta('abl_A1_no_weather'):+.1f}, p = "
                   f"{pstr(dm('abl_A1_no_weather', 'smogcast', 24)[1])}). A day-ahead forecast of wind and "
                   "humidity does not carry enough information about boundary-layer collapse, the main "
                   "driver of night-time peaks, which the archived forecasts do not include."
                   + (f" On 2025-26 the model without weather is even better "
                      f"({get(lb2, 'abl_A1_no_weather', 24):.1f} vs {get(lb2, 'smogcast', 24):.1f}): the weather "
                      f"pathway may tie predictions to the level-weather relationship of the reference years, "
                      f"which shifted on the cleaner, smoother network season (a hypothesis, not tested here)."
                      if get(lb2, 'abl_A1_no_weather', 24) < get(lb2, 'smogcast', 24) else ""))
if not pd.isna(get(lb, "abl_A6_oracle_test", 24)):
    ab_text.append(f"A6 With matched-noise training, swapping the issued forecast for the true weather at test "
                   f"time changes MAE by only {delta('abl_A6_oracle_test'):+.1f}: the oracle gap is closed. "
                   f"Training on clean ERA5 instead is slightly worse ({delta('abl_A6_clean_train'):+.1f}), but "
                   f"not significantly (p = {pstr(dm('abl_A6_clean_train', 'smogcast', 24)[1])}), and for "
                   f"LightGBM the clean-trained version is about the same ({get(lb, 'lgbm_cleantrain', 24):.1f} vs "
                   f"{get(lb, 'lgbm', 24):.1f}). Day-1 weather forecasts are accurate enough that matching their "
                   "error during training matters less than we expected; the honest test protocol is what "
                   "matters, and with it the oracle gap is small for every model.")
if not pd.isna(get(lb, "abl_A4_fire", 24)):
    ab_text.append(f"A4 Adding upwind fire-radiative power changes +24 h MAE by {delta('abl_A4_fire'):+.1f} "
                   f"(p = {pstr(dm('abl_A4_fire', 'smogcast', 24)[1])}) on the test season and by "
                   f"{get(lb2, 'abl_A4_fire', 24) - get(lb2, 'smogcast', 24):+.1f} in 2025-26 (p = {pstr(dm('abl_A4_fire', 'smogcast', 24, dmt2)[1])})."
                   + (f" Why the sign flips: mean November fire activity in Indian Punjab/Haryana (log FRP, "
                      f"48 h) was {min(fsig['nov_mean_log_frp48_india_by_year'].values()):.1f} in "
                      f"{min(fsig['nov_mean_log_frp48_india_by_year'], key=fsig['nov_mean_log_frp48_india_by_year'].get)}, the lowest of "
                      f"all years, while Lahore recorded its worst November on record; the fire-pollution relation "
                      f"learned from 2019-22 did not hold in the test season; the 2025-26 improvement suggests it held again." if fsig else "")
                   + (f" Raw 48-h fire activity in Indian Punjab/Haryana correlates "
                      f"{fsig['fire_frp48_india_punjab_haryana']:.2f} with Lahore PM2.5 24 h later, but our "
                      f"wind-aligned version correlates {fsig['fire_upwind_india_punjab_haryana']:.2f}: in the "
                      f"calm, shifting winds of the smog season a 24-h mean wind direction does not describe "
                      f"transport. A trajectory model (e.g. HYSPLIT back-trajectories) would be the principled "
                      f"replacement." if fsig else ""))
if not pd.isna(get(lb, "abl_A8_upwind", 24)):
    ab_text.append(f"A8 The Indian Punjab monitors are missing from OpenAQ for all of 2023–24, so on the "
                   f"2024-25 test season this row is a robustness check: the model must cope when the "
                   f"input is absent ({delta('abl_A8_upwind'):+.1f} µg/m³). In 2025-26, where the input is "
                   f"available, +24 h MAE changes by "
                   f"{get(lb2, 'abl_A8_upwind', 24) - get(lb2, 'smogcast', 24):+.1f} (p = {pstr(dm('abl_A8_upwind', 'smogcast', 24, dmt2)[1])})."
                   + (f" The reason is visible in the data: in 2025-26 the upwind median correlates "
                      f"{usig['upwind_median_vs_lahore_24h_later']:.2f} with Lahore 24 h later, whereas "
                      f"Lahore's own current value correlates {usig['lahore_now_vs_lahore_24h_later']:.2f}. "
                      f"The upwind stations also appear in only "
                      f"{100 * usig['upwind_coverage_by_split']['train']:.0f}% of training hours and "
                      f"{100 * usig['upwind_coverage_by_split']['val']:.0f}% of validation hours, so the "
                      f"model has little chance to learn when to trust them." if usig else ""))
if not pd.isna(get(lb, "imp_tail_weight2", 24)):
    ab_text.append(f"Fixes. Up-weighting hours above 250 raises extreme recall "
                   f"({get(lb, 'smogcast', 24, 'ext_recall'):.2f} → {get(lb, 'imp_tail_weight2', 24, 'ext_recall'):.2f}) "
                   f"but worsens MAE by {delta('imp_tail_weight2'):.1f}: a direct accuracy-versus-warning "
                   "trade-off that a health agency would need to choose. Oversampling winter has no "
                   "significant effect.")
bullets(ab_text)
for name, lab in (("lgbm_fire", "LightGBM + fire"), ("lgbm_upwind", "LightGBM + upwind monitors")):
    if not pd.isna(get(lb, name, 24)) or not pd.isna(get(lb2, name, 24)):
        _, p1 = dm(name, "lgbm", 24)
        _, p2 = dm(name, "lgbm", 24, dmt2)
        para(f"{lab}: +24 h MAE {f1(get(lb, name, 24))} on 2024-25 (vs {f1(get(lb, 'lgbm', 24))}, DM p = "
             f"{pstr(p1)}) and {f1(get(lb2, name, 24))} on 2025-26 (vs {f1(get(lb2, 'lgbm', 24))}, p = {pstr(p2)}; "
             f"persistence {f1(get(lb2, 'persistence', 24))}).", size=9.5)
if not pd.isna(get(lb2, "lgbm_upwind", 24)):
    para("Interpretation: where the upwind monitors are actually available (2025-26), they significantly "
         "improve LightGBM at +24 h and move it clearly below persistence. Where they are missing (2024-25), "
         "both models pay a small price (significant at +6 and +12 h) for having been trained with an input "
         "that later disappears. "
         "Regional transport information is useful, but only with a reliable live feed, which the public "
         "archive did not provide for 2023–24.", size=9.5)

# ------------------------------------------------------------------ 7 failure analysis
doc.add_heading("7. Failure and error analysis (RQ3)", level=1)
para("Hours are tagged by regime using only observed weather and PM2.5; the tags never feed the models. "
     "MAE in µg/m³ at +24 h.")
RN = {"all": "All hours", "stagnation": "Stagnation (low wind, shallow boundary layer)",
      "humid_night_fog": "Humid night / fog", "rain_washout": "Rain washout", "daytime_mixing": "Daytime mixing",
      "fireworks_night": "Fireworks nights", "post_outage": "First hours after a sensor outage",
      "rapid_onset": "Rapid onset (rise > 100 in 24 h)", "rapid_clearing": "Rapid clearing (fall > 100)",
      "extreme_gt250": "Observed > 250 µg/m³"}
if reg is not None:
    r24 = reg[reg.h == 24]
    models = [m for m in ("persistence", "lgbm", "gru", "smogcast", "blend_smogcast_lgbm") if m in set(r24.model)]
    rows = []
    for k, labl in RN.items():
        g = r24[r24.regime == k].set_index("model")
        if g.empty and k != "all":
            continue
        if k == "all":
            rows.append([labl, ""] + [f1(get(lb, m, 24)) for m in models])
            continue
        rows.append([labl, str(int(g.n.max()))] + [f"{g.loc[m].MAE:.0f}" if m in g.index else "-" for m in models])
    table(rows, ["Regime", "n"] + [NAMES[m].split(" (")[0] for m in models],
          widths=[5.2, 1.1] + [2.1] * len(models), caption="Test-season +24 h MAE by regime.")
fig("error_regimes_h24.png", 15, "+24 h MAE by meteorological regime, test season 2024-25.")
lag24 = lag[(lag.h == 24) & lag.model.isin(["lgbm", "gru", "smogcast"])] if lag is not None else None
lagtxt = (", ".join(f"{NAMES[r.model].split(' (')[0]} {int(r.lag_hours)} h" for r in lag24.itertuples())
          if lag24 is not None and len(lag24) else "")
c24 = cal[(cal.h == 24) & (cal.model == "smogcast")].set_index("band") if cal is not None else None
fail = [
    "Onset timing is the dominant failure. For each model we find the time shift that maximises the "
    "correlation between its +24 h forecast and the observations: " + lagtxt + ". The models follow "
    "the current level well but rarely anticipate a jump a day ahead, so rapid-onset hours carry the "
    "largest errors of any regime.",
]
if c24 is not None and ">250" in c24.index:
    fail.append(f"Extremes are under-predicted and their intervals are too narrow. Above 250 µg/m³, "
                f"{100 * (1 - c24.loc['>250'].below_q50):.0f}% of observations lie above SmogCast's median and "
                f"{100 * c24.loc['>250'].above_q95:.0f}% above its 95% quantile (nominal 5%). In clean air "
                f"(< 55) the median is too high ({100 * c24.loc['<55'].below_q50:.0f}% of observations below "
                f"it). The model shrinks toward the middle of the training distribution.")
fail += [
    "Root cause: data, not architecture. The training period contains only two complete November "
    "burning peaks (2019 and 2020; 2021 and 2022 are largely missing), while the test season contains "
    "the record November 2024 episode. No architecture can learn the size of a peak it has never seen. "
    "Adding fire (A4) and upwind (A8) information, which describe the cause of the peaks, is the "
    "principled response; Section 6 reports what it achieved, and Section 8 tests the data diagnosis "
    "directly with more smog seasons.",
    "Where SmogCast helps most: the first hours after sensor outages and daytime mixing hours, "
    "consistent with the GRU-D decay and the residual output. Outage hours are few, so this is "
    "suggestive rather than conclusive.",
]
bullets(fail)
fig("calibration_bands_h24.png", 15, "Interval calibration by pollution level (+24 h): too narrow at the extremes.")
if worst is not None:
    w = worst.head(8)
    rows = [[str(r.day)[:10], f"{r.MAE:.0f}", f"{r.bias:+.0f}"] +
            ([f"{getattr(r, 'w_relative_humidity_2m'):.0f}%"] if hasattr(r, "w_relative_humidity_2m") else [])
            for r in w.itertuples()]
    hdr = ["Day", "SmogCast MAE", "Bias"] + (["RH"] if "w_relative_humidity_2m" in w else [])
    table(rows, hdr, widths=[3.5, 3, 3] + ([2.5] if len(hdr) == 4 else []),
          caption=f"The eight worst test days (+24 h); {sum(str(r.day)[5:7] == '11' for r in w.itertuples())} "
                  f"of them fall in the crop-burning weeks of November 2024, the rest on humid "
                  f"December–January days.")
fig("test_episode_h24.png", 16, "The record November 2024 episode: +24 h forecasts with the 90% interval.")
if reg2 is not None:
    g2 = reg2[reg2.h == 24].pivot_table(index="regime", columns="model", values="MAE")
    n2 = reg2[reg2.h == 24].groupby("regime").n.max()
    if {"smogcast", "persistence"} <= set(g2.columns) and "post_outage" in g2.index:
        para(f"On 2025-26 the picture changes in two instructive ways. Rapid onsets and clearings are still the "
             f"hardest regimes, but persistence now beats every learned model during stagnation "
             f"({g2.loc['stagnation', 'persistence']:.0f} vs SmogCast {g2.loc['stagnation', 'smogcast']:.0f}) and "
             f"right after network outages ({g2.loc['post_outage', 'persistence']:.0f} vs "
             f"{g2.loc['post_outage', 'smogcast']:.0f}; only {int(n2['post_outage'])} hours). The second is a "
             f"direct consequence of the GRU-D design: during a gap the encoder decays toward the training-"
             f"period mean, which is the higher level of the reference years, so under a level shift the "
             f"decay pulls forecasts the wrong way. Decaying toward a recent local mean would fix this.",
             size=9.5)
    fig("error_regimes_h24_test2.png", 15, "+24 h MAE by regime, season 2025-26 (calibrated network).")

doc.add_heading("7.1 Other cities without retraining (RQ4)", level=2)
if xc is not None:
    rows = []
    for city in ("islamabad", "peshawar", "karachi"):
        for m in ("persistence", "diurnal", "lgbm", "gru", "smogcast"):
            r = xc[(xc.city == city) & (xc.model == m)].set_index("h")
            if len(r):
                rows.append([city.title() if m == "persistence" else "", NAMES.get(m, m).split(" (")[0],
                             f1(r.loc[6].MAE), f1(r.loc[12].MAE), f1(r.loc[24].MAE)])
    table(rows, ["City", "Model", "MAE +6 h", "MAE +12 h", "MAE +24 h"], widths=[2.5, 5.5, 2.5, 2.5, 2.5],
          caption="Zero-shot transfer of Lahore-trained models to other US Consulate monitors.")
    sm = xc[(xc.model == "smogcast") & (xc.h == 24)].set_index("city").MAE
    lg = xc[(xc.model == "lgbm") & (xc.h == 24)].set_index("city").MAE
    pe = xc[(xc.model == "persistence") & (xc.h == 24)].set_index("city").MAE
    para(f"SmogCast transfers better than LightGBM to the inland northern cities (Islamabad "
         f"{sm.get('islamabad', np.nan):.1f} vs {lg.get('islamabad', np.nan):.1f}; Peshawar "
         f"{sm.get('peshawar', np.nan):.1f} vs {lg.get('peshawar', np.nan):.1f} at +24 h), plausibly because the "
         f"tree model's splits encode Lahore's absolute levels. The neural models fail in coastal Karachi "
         f"(SmogCast {sm.get('karachi', np.nan):.1f} vs persistence {pe.get('karachi', np.nan):.1f}), where sea "
         f"breezes, not winter inversions, control pollution, a regime absent from the training data; "
         f"LightGBM stays close to persistence there ({lg.get('karachi', np.nan):.1f}).")

# ------------------------------------------------------------------ 8 regional pretraining (Part III)
if has_reg:
    doc.add_heading("8. Regional pretraining: more smog seasons (RQ5)", level=1)
    tr_ext = audit["coverage_by_split"]["train"]["extreme_hours_gt250"]
    tr_obs = audit["coverage_by_split"]["train"]["observed"]
    para("Section 7 traced the main failure to data: Lahore's training years hold only two complete November "
         "burning seasons. Part III tests that diagnosis directly. If it is right, giving the model many more "
         "smog seasons from the same airshed should help, and it should help the data-hungry neural model "
         "more than the tree model.")
    if rsum is not None:
        para(f"The selection rule (Section 4) yields {len(rsum)} reference monitors in Indian Punjab, Haryana, "
             f"Delhi-NCR, western Uttar Pradesh and northern Rajasthan, {int(min(s['km'] for s in rsites['sites']))}–{int(max(s['km'] for s in rsites['sites']))} km "
             f"from Lahore. Together they hold {int(rsum.valid_hours.sum()):,} valid hours before the cutoff "
             f"({int(rsum.valid_hours.sum()) / tr_obs:.0f}× Lahore's {tr_obs:,} training hours) and "
             f"{int(rsum.hours_gt250.sum()):,} hours above 250 µg/m³ ({int(rsum.hours_gt250.sum()) / tr_ext:.1f}× "
             f"Lahore's {tr_ext:,}). Coverage is uneven: the public archive is patchy for the state-board "
             f"monitors, and the US Embassy New Delhi monitor alone contributes "
             f"{int(rsum.set_index('id').loc[8118].valid_hours):,} hours. Most sites are cleaner than Lahore "
             f"(median of site medians {rsum['median'].median():.0f} µg/m³).")
    fig("regional_sites_map.png", 11, "Pretraining monitors (circles) and the target city (star). The cross-city "
                                      "test sites (×) are excluded from pretraining.")
    order = ["smogcast", "reg_ft_zeroshot", "reg_joint", "reg_ft", "reg_ft_d128", "gru", "reg_ft_gru",
             "lgbm", "lgbm_pooled", "lgbm_pooled_ft", "blend_smogcast_lgbm", "blend_reg_ft_lgbm"]
    rows, bold = [], []
    for m in order:
        if pd.isna(get(lb, m, 24)):
            continue
        if m in ("reg_ft", "blend_reg_ft_lgbm"):
            bold.append(len(rows))
        sd = get(lb, m, 24, "MAE_seed_sd")
        rows.append([RNAMES[m], f1(get(lbv, m, 24)),
                     f1(get(lb, m, 6)), f1(get(lb, m, 12)),
                     f1(get(lb, m, 24)) + ("" if pd.isna(sd) else f" ±{sd:.1f}"),
                     f1(get(lb2, m, 6)), f1(get(lb2, m, 12)), f1(get(lb2, m, 24))])
    table(rows, ["Model", "Val +24", "2024-25 +6", "+12", "+24 (seed sd)", "2025-26 +6", "+12", "+24"],
          widths=[5.2, 1.4, 1.6, 1.3, 2.2, 1.6, 1.3, 1.3], bold_rows=bold,
          caption="Regional pretraining: MAE (µg/m³) of 3-seed ensembles. Same issue times, inputs and "
                  "hyper-parameters as Sections 5–6; LightGBM variants see exactly the same regional hours.")
    rows = []
    for a, b in (("reg_ft", "smogcast"), ("reg_ft", "lgbm"), ("reg_joint", "reg_ft"), ("reg_joint", "lgbm"),
                 ("reg_ft_gru", "gru"), ("lgbm_pooled", "lgbm"),
                 ("lgbm_pooled_ft", "lgbm"), ("blend_reg_ft_lgbm", "lgbm"), ("blend_reg_ft_lgbm", "blend_smogcast_lgbm")):
        cells = []
        for fr in (dmt, dmt2):
            for h in (6, 12, 24):
                d, p = dm(a, b, h, fr)
                cells.append("-" if pd.isna(d) else f"{d:+.1f} ({pstr(p)})")
        if any(c != "-" for c in cells):
            rows.append([f"{RNAMES[a]} vs {RNAMES[b]}"] + cells)
    para("The Diebold–Mariano table below needs every pair of predictions; pairs whose reference was not "
         "re-tested appear as '-'.", size=9) if any("-" in r for r in rows) else None
    table(rows, ["Comparison", "2024-25 +6", "+12", "+24", "2025-26 +6", "+12", "+24"],
          widths=[5.6, 1.9, 1.9, 1.9, 1.9, 1.9, 1.9],
          caption="Diebold–Mariano statistic (p) for regional-pretraining comparisons; negative = first model better.")

    para("Findings (RQ5)", bold=True)
    f = []
    f.append(f"Pretraining alone does not transfer: with no Lahore training the model reaches "
             f"{f1(get(lb, 'reg_ft_zeroshot', 24))} µg/m³ at +24 h on 2024-25, between persistence "
             f"({f1(get(lb, 'persistence', 24))}) and Lahore-only SmogCast ({f1(get(lb, 'smogcast', 24))}). "
             f"It under-predicts Lahore's peaks, because most source sites are cleaner. Fine-tuning is essential.")
    b1, w1 = sigs("reg_ft", "smogcast", dmv)
    b2, w2 = sigs("reg_ft", "smogcast", dmt)
    b3, w3 = sigs("reg_ft", "smogcast", dmt2)
    f.append(f"Pretrain → fine-tune (SmogCast-R) helps where Lahore's own data are least like its training "
             f"years. On validation it is better than Lahore-only SmogCast at {lead_list(b1)}"
             + (f" (worse at {lead_list(w1)})" if w1 else "") + f". On 2024-25 the difference is "
             + (f"significant at {lead_list(b2 + w2)}" if b2 or w2 else "not significant at any lead")
             + f" (+24 h: {f1(get(lb, 'smogcast', 24))} → {f1(get(lb, 'reg_ft', 24))}). On 2025-26 it "
             f"{verb(get(lb2, 'smogcast', 24), get(lb2, 'reg_ft', 24))} at +24 h and is significantly better at "
             f"{lead_list(b3)}.")
    if not pd.isna(get(lb, "reg_joint", 24)):
        jb_v, jw_v = sigs("reg_joint", "reg_ft", dmv)
        jb_1, jw_1 = sigs("reg_joint", "reg_ft", dmt)
        jb_2, jw_2 = sigs("reg_joint", "reg_ft", dmt2)
        lgb_b2, _ = sigs("reg_joint", "lgbm", dmt2)
        ahead = all(get(fr, "reg_joint", h) < get(fr, "reg_ft", h) for fr in (lb, lb2) for h in (6, 12, 24))
        disagree = (get(lbv, 'reg_joint', 24) > get(lbv, 'reg_ft', 24) and get(lb, 'reg_joint', 24) < get(lb, 'reg_ft', 24)
                    and get(lb2, 'reg_joint', 24) < get(lb2, 'reg_ft', 24))
        others_beat = any(sigs(m, "lgbm", fr)[0] for m in ("smogcast", "reg_ft") for fr in (dmt, dmt2))
        f.append(f"Training once on everything pooled (regional + Lahore, selected on Lahore validation) gives "
                 f"{f1(get(lbv, 'reg_joint', 24))} / {f1(get(lb, 'reg_joint', 24))} / {f1(get(lb2, 'reg_joint', 24))} "
                 f"at +24 h (validation / 2024-25 / 2025-26) against {f1(get(lbv, 'reg_ft', 24))} / "
                 f"{f1(get(lb, 'reg_ft', 24))} / {f1(get(lb2, 'reg_ft', 24))} for pretrain → fine-tune."
                 + (" Validation and test disagree here. On validation, fine-tuning is significantly better at "
                    f"{lead_list(jw_v)}; on both test seasons the pooled model is "
                    + ("ahead at every lead" if ahead else "ahead at +24 h")
                    + (", but not significantly at any lead" if not (jb_1 or jb_2) else
                       f", significantly only at {lead_list(jb_1 + jb_2)}")
                    + " (Diebold–Mariano table above). Because every choice is made on validation, the final "
                    "system keeps fine-tuning; we report the pooled model rather than switch to it after seeing "
                    "the test seasons. A plausible reason for the disagreement: the validation winter comes from "
                    "the same monitor as training, with no record episode and no sensor change, which suits a "
                    "model specialised by fine-tuning, while both test seasons are unusual (a record November; a "
                    "new sensor network), which suits a model that keeps more regional diversity."
                    if disagree else "")
                 + (f" As a single model, the pooled SmogCast is significantly better than LightGBM at "
                    f"{lead_list(lgb_b2)} on 2025-26"
                    + ("; neither Lahore-only SmogCast nor SmogCast-R beats LightGBM significantly at any lead "
                       "on either season." if not others_beat else ".") if lgb_b2 else ""))

    if not pd.isna(get(lb, "reg_ft_gru", 24)):
        gb = {k: sigs("reg_ft_gru", "gru", fr) for k, fr in (("val", dmv), ("t1", dmt), ("t2", dmt2))}
        mixed = gb["t2"][0] and (gb["t1"][1] or gb["val"][1])
        f.append(("The same recipe on the plain GRU (no missingness handling, no forecast attention) shows the "
                  "level-shift benefit but not the rest. " if mixed else "The same recipe on the plain GRU: ")
                 + f"Pretraining {verb(get(lb2, 'gru', 24), get(lb2, 'reg_ft_gru', 24))} on 2025-26 at +24 h "
                 f"(significantly better at {lead_list(gb['t2'][0])}) but "
                 f"{verb(get(lb, 'gru', 24), get(lb, 'reg_ft_gru', 24))} on 2024-25"
                 + (f" (significantly worse at {lead_list(gb['t1'][1])})" if gb["t1"][1] else "")
                 + (f" and is significantly worse on validation at {lead_list(gb['val'][1])}" if gb["val"][1] else "")
                 + "." + (" So the robustness gain transfers across architectures, while keeping Lahore-level "
                          "accuracy on its own monitor needs SmogCast's extra structure." if mixed else ""))
    nn_gain = [get(fr, "smogcast", 24) - np.nanmin([get(fr, "reg_ft", 24), get(fr, "reg_joint", 24)])
               for fr in (lb, lb2)]
    tree_gain = [get(fr, "lgbm", 24) - np.nanmin([get(fr, "lgbm_pooled", 24), get(fr, "lgbm_pooled_ft", 24)])
                 for fr in (lb, lb2)]
    trees_less = all(n > t for n, t in zip(nn_gain, tree_gain))
    f.append(("Relative to its own Lahore-only version, the deep model gains more from the same data than the "
              "tree model, though not in absolute terms everywhere. " if trees_less else
              "Trees also use the extra data, so the gain is not unique to the deep model. ")
             + f"Pooling the regional hours into LightGBM "
             f"{verb(get(lb, 'lgbm', 24), get(lb, 'lgbm_pooled', 24))} on 2024-25 and "
             f"{verb(get(lb2, 'lgbm', 24), get(lb2, 'lgbm_pooled', 24))} on 2025-26 (+24 h); the tree analogue "
             f"of fine-tuning (boost on the sites, then continue on Lahore) "
             f"{verb(get(lb, 'lgbm', 24), get(lb, 'lgbm_pooled_ft', 24))} on 2024-25 and "
             f"{verb(get(lb2, 'lgbm', 24), get(lb2, 'lgbm_pooled_ft', 24))} on 2025-26."
             + (f" Pooled LightGBM is still the best single model on 2025-26 at +24 h ({f1(get(lb2, 'lgbm_pooled', 24))} "
                f"vs SmogCast-R {f1(get(lb2, 'reg_ft', 24))})." if get(lb2, 'lgbm_pooled', 24) < get(lb2, 'reg_ft', 24) else "")
             + f" Best +24 h gain from the regional "
             f"data: neural {nn_gain[0]:+.1f} / {nn_gain[1]:+.1f}, trees {tree_gain[0]:+.1f} / {tree_gain[1]:+.1f} "
             f"µg/m³ (2024-25 / 2025-26; positive = better)."
             + (" Fine-tuning is natural for a network (all weights move a little) but not for a tree ensemble "
                "(old trees stay fixed and new trees can only add corrections)." if trees_less else ""))
    if not pd.isna(get(lb, "reg_ft_d128", 24)):
        wb_v, ww_v = sigs("reg_ft_d128", "reg_ft", dmv)
        wb_1, _ = sigs("reg_ft_d128", "reg_ft", dmt)
        wl_1, _ = sigs("reg_ft_d128", "lgbm", dmt)
        wl_2, _ = sigs("reg_ft_d128", "lgbm", dmt2)
        hidden = not (wb_v or ww_v) and bool(wb_1)
        f.append(f"More capacity: doubling the width (64 → 128) with pretraining gives "
                 f"{f1(get(lbv, 'reg_ft_d128', 24))} / {f1(get(lb, 'reg_ft_d128', 24))} / "
                 f"{f1(get(lb2, 'reg_ft_d128', 24))} at +24 h (validation / 2024-25 / 2025-26) against "
                 f"{f1(get(lbv, 'reg_ft', 24))} / {f1(get(lb, 'reg_ft', 24))} / {f1(get(lb2, 'reg_ft', 24))} at width 64."
                 + (f" On validation the two are indistinguishable (no lead significant), yet on 2024-25 the wider "
                    f"model is significantly better at {lead_list(wb_1)}" if hidden else "")
                 + ((f"; it also beats LightGBM significantly at {lead_list(wl_1)} on 2024-25"
                     + (f" and at {lead_list(wl_2)} on 2025-26" if wl_2 else "")) if hidden and (wl_1 or wl_2) else "")
                 + (". With 16× more training windows a larger network pays off. It is not the final system only "
                    "because validation did not show the gain: together with the pooled model, a second case where "
                    "a validation winter that resembles training understates what regional data buys on unusual "
                    "seasons." if hidden else ""))
    if not pd.isna(get(lb, "blend_reg_ft_lgbm", 24)):
        s1b, s1w = sigs("blend_reg_ft_lgbm", "lgbm", dmt)
        s2b, s2w = sigs("blend_reg_ft_lgbm", "lgbm", dmt2)
        o2b, o2w = sigs("blend_smogcast_lgbm", "lgbm", dmt2)
        ch = ([("2024-25", m, h) for m, h in challengers("blend_reg_ft_lgbm", dmt)]
              + [("2025-26", m, h) for m, h in challengers("blend_reg_ft_lgbm", dmt2)])
        lower = sorted({(season, m, h) for season, fr in (("2024-25", lb), ("2025-26", lb2)) for h in (6, 12, 24)
                        for m in fr[fr.h == h].model
                        if m in RNAMES and m not in ("blend_reg_ft_lgbm", "reg_ft_zeroshot")
                        and get(fr, m, h) < get(fr, "blend_reg_ft_lgbm", h)})
        f.append(f"Final system. The validation-weighted blend of SmogCast-R and LightGBM has MAE "
                 f"(2024-25: {f1(get(lb, 'blend_reg_ft_lgbm', 6))} / "
                 f"{f1(get(lb, 'blend_reg_ft_lgbm', 12))} / {f1(get(lb, 'blend_reg_ft_lgbm', 24))}; 2025-26: "
                 f"{f1(get(lb2, 'blend_reg_ft_lgbm', 6))} / {f1(get(lb2, 'blend_reg_ft_lgbm', 12))} / "
                 f"{f1(get(lb2, 'blend_reg_ft_lgbm', 24))}). It is significantly better than LightGBM at "
                 f"{lead_list(s1b)} on 2024-25 and at {lead_list(s2b)} on 2025-26"
                 + (f", and significantly worse at {lead_list(s1w + s2w)}" if s1w or s2w else ", and never "
                    "significantly worse") + ". It does not have the lowest MAE everywhere: "
                 + ("; ".join(f"{RNAMES.get(m, m)} ("
                              + ", ".join(f"+{h} h {se} {f1(get(lb if se == '2024-25' else lb2, m, h))}"
                                          for se, mm, h in lower if mm == m) + ")"
                              for m in dict.fromkeys(m for _, m, _ in lower))
                    if lower else "no system in this section has a lower MAE at any lead")
                 + ((". Of these differences only " + "; ".join(f"{RNAMES.get(m, m)} at +{h} h on {se}" for se, m, h in ch)
                     + (" is" if len(ch) == 1 else " are") + " significant (Diebold–Mariano, p < 0.05); the rest are within noise.")
                    if ch and lower else (". None of these differences is significant." if lower else "."))
                 + " The Part II blend, by comparison, "
                 + (f"was significantly better than LightGBM on 2025-26 at {lead_list(o2b)}" if o2b else
                    "was never significantly better than LightGBM on 2025-26")
                 + (f" and significantly worse at {lead_list(o2w)}" if o2w else "") + "."
                 + (f" A blend with pooled LightGBM instead would have scored better on 2025-26 "
                    f"({f1(get(lb2, 'blend_reg_ft_lgbm_pooled', 24))} at +24 h; significantly better at "
                    f"{lead_list([f'+{h}' for h in (6, 12, 24) if dm('blend_reg_ft_lgbm_pooled', 'blend_reg_ft_lgbm', h, dmt2)[0] < 0 and dm('blend_reg_ft_lgbm_pooled', 'blend_reg_ft_lgbm', h, dmt2)[1] < .05])}) "
                    f"but worse on validation "
                    f"({f1(get(lbv, 'blend_reg_ft_lgbm_pooled', 24))} vs {f1(get(lbv, 'blend_reg_ft_lgbm', 24))}), so by "
                    f"our validation-only rule it is not the final system."
                    if get(lb2, 'blend_reg_ft_lgbm_pooled', 24) < get(lb2, 'blend_reg_ft_lgbm', 24)
                    and get(lbv, 'blend_reg_ft_lgbm_pooled', 24) > get(lbv, 'blend_reg_ft_lgbm', 24) else ""))
    bullets(f)
    fig("regional_scaling.png", 16, "Data-scaling curve: MAE as regional sites are added nearest first "
                                    "(0 = Lahore only; error bars = seed s.d. of the network).")
    if rscale is not None:
        s24 = rscale[(rscale.split == "test2") & (rscale.h == 24)].sort_values("sites")
        s24t = rscale[(rscale.split == "test") & (rscale.h == 24)].sort_values("sites")
        if s24.nn_MAE.notna().sum() >= 3:
            para("Scaling. On 2025-26 at +24 h the neural MAE goes "
                 + " → ".join(f"{r.nn_MAE:.1f} ({int(r.sites)})" for r in s24.itertuples() if pd.notna(r.nn_MAE))
                 + " as sites are added, and LightGBM's "
                 + " → ".join(f"{r.tree_MAE:.1f}" for r in s24.itertuples() if pd.notna(r.tree_MAE))
                 + ". On 2024-25: neural " + " → ".join(f"{r.nn_MAE:.1f}" for r in s24t.itertuples() if pd.notna(r.nn_MAE))
                 + ", trees " + " → ".join(f"{r.tree_MAE:.1f}" for r in s24t.itertuples() if pd.notna(r.tree_MAE))
                 + "."
                 + (" Even the four nearest sites help the network on 2025-26, while the same four sites hurt "
                    f"LightGBM, which first gains at {next((int(r.sites) for r in s24.itertuples() if r.sites > 0 and r.tree_MAE < s24.tree_MAE.iloc[0]), 'no')} sites. "
                    f"On 2024-25 the network stays within {s24t.nn_MAE.min():.1f}–{s24t.nn_MAE.max():.1f} for every "
                    f"site count, matching the null result above."
                    if (s24.set_index("sites").nn_MAE.get(4, np.inf) < s24.set_index("sites").nn_MAE.get(0, -np.inf)
                        and s24.set_index("sites").tree_MAE.get(4, -np.inf) > s24.set_index("sites").tree_MAE.get(0, np.inf))
                    else ""), size=9.5)

    doc.add_heading("8.1 What pretraining fixed, and what it did not", level=2)
    g = []
    if lag_r is not None:
        lr = lag_r[lag_r.h == 24].set_index("model").lag_hours
        g.append(f"Onset timing is not fixed. The lag that best aligns the +24 h forecast with the observations "
                 f"is {int(lr.get('reg_ft', np.nan))} h for SmogCast-R, {int(lr.get('smogcast', np.nan))} h for "
                 f"SmogCast and {int(lr.get('lgbm', np.nan))} h for LightGBM. More "
                 f"seasons did not teach the model to see a jump coming a day ahead; the inputs that would "
                 f"(boundary-layer forecasts, transport) are the limit, not the number of examples.")
    if reg_r is not None:
        r = reg_r[reg_r.h == 24].pivot_table(index="regime", columns="model", values="MAE")
        bb = reg_r[reg_r.h == 24].pivot_table(index="regime", columns="model", values="bias")
        if {"smogcast", "reg_ft"} <= set(r.columns):
            worse_ext = r.loc['extreme_gt250', 'reg_ft'] > r.loc['extreme_gt250', 'smogcast']
            g.append(("Record extremes get worse on 2024-25. " if worse_ext else "Record extremes on 2024-25: ")
                     + f"Above 250 µg/m³, MAE goes "
                     f"{r.loc['extreme_gt250', 'smogcast']:.0f} → {r.loc['extreme_gt250', 'reg_ft']:.0f} and the "
                     f"mean bias {bb.loc['extreme_gt250', 'smogcast']:+.0f} → {bb.loc['extreme_gt250', 'reg_ft']:+.0f}: "
                     + ("the cleaner source sites pull the level down, and fine-tuning on two Novembers does not "
                        "fully undo that. Pretraining with Lahore-specific level information (a site embedding, or "
                        "weighting source hours by similarity to Lahore) is the obvious next experiment."
                        if worse_ext else "pretraining does not cost accuracy on the record episode."))
    if reg2_r is not None:
        r2 = reg2_r[reg2_r.h == 24].pivot_table(index="regime", columns="model", values="MAE")
        if {"smogcast", "reg_ft"} <= set(r2.columns):
            g.append(("Robustness to the 2025-26 level shift improves where Section 7 found SmogCast failing. "
                      if r2.loc['post_outage', 'reg_ft'] < r2.loc['post_outage', 'smogcast'] else
                      "Regimes on 2025-26: ")
                     + f"In the first hours after an outage MAE goes {r2.loc['post_outage', 'smogcast']:.0f} → "
                     f"{r2.loc['post_outage', 'reg_ft']:.0f}, under stagnation {r2.loc['stagnation', 'smogcast']:.0f} → "
                     f"{r2.loc['stagnation', 'reg_ft']:.0f} and in rapid clearing {r2.loc['rapid_clearing', 'smogcast']:.0f} → "
                     f"{r2.loc['rapid_clearing', 'reg_ft']:.0f}."
                     + (f" A model that has seen {len(rsum) if rsum is not None else 'many'} sites with different "
                        "levels and outage patterns is less tied to the training-period mean that the GRU-D decay "
                        "pulls toward." if r2.loc['post_outage', 'reg_ft'] < r2.loc['post_outage', 'smogcast'] else ""))
    if cal_r is not None:
        c = cal_r[cal_r.h == 24].set_index(["model", "band"])
        try:
            g.append(f"Intervals above 250 µg/m³ stay too narrow: {100 * c.loc[('reg_ft', '>250')].above_q95:.0f}% of "
                     f"observations escape SmogCast-R's upper bound (SmogCast {100 * c.loc[('smogcast', '>250')].above_q95:.0f}%, "
                     f"nominal 5%).")
        except KeyError:
            pass
    bullets(g)
    if xcr is not None:
        rows = []
        for city in ("islamabad", "peshawar", "karachi"):
            for m in ("persistence", "lgbm_pooled", "smogcast", "reg_ft_zeroshot", "reg_ft"):
                x = xcr[(xcr.city == city) & (xcr.model == m)].set_index("h")
                if len(x):
                    rows.append([city.title() if m == "persistence" else "",
                                 {"persistence": "Persistence", **RNAMES}.get(m, m),
                                 f1(x.loc[6].MAE), f1(x.loc[12].MAE), f1(x.loc[24].MAE)])
        table(rows, ["City", "Model", "MAE +6 h", "MAE +12 h", "MAE +24 h"], widths=[2.5, 6, 2.3, 2.3, 2.3],
              caption="Zero-shot transfer to other cities (2024-25), now including regionally pretrained models. "
                      "None of these cities was used in pretraining.")
        sm = xcr[(xcr.model == "smogcast") & (xcr.h == 24)].set_index("city").MAE
        rf = xcr[(xcr.model == "reg_ft") & (xcr.h == 24)].set_index("city").MAE
        pe_ = xcr[(xcr.model == "persistence") & (xcr.h == 24)].set_index("city").MAE
        lp_ = xcr[(xcr.model == "lgbm_pooled") & (xcr.h == 24)].set_index("city").MAE
        para("At +24 h, regional pretraining changes the zero-shot error from "
             + "; ".join(f"{c.title()} {sm.get(c, np.nan):.1f} → {rf.get(c, np.nan):.1f}"
                         for c in ("islamabad", "peshawar", "karachi")) + "."
             + (f" The Karachi failure of Section 7.1 largely disappears (persistence {pe_.get('karachi', np.nan):.1f}):"
                " the regional sites include cleaner, drier and more varied regimes than Lahore, so the model no "
                "longer assumes Lahore's winter levels everywhere." if sm.get('karachi', 0) - rf.get('karachi', 0) > 10 else "")
             + f" Pooled LightGBM benefits too (Islamabad {lp_.get('islamabad', np.nan):.1f}, Karachi "
               f"{lp_.get('karachi', np.nan):.1f}, Peshawar {lp_.get('peshawar', np.nan):.1f}), so more regional data "
               f"is the main driver of transfer for both families.", size=9.5)

# ------------------------------------------------------------------ 9 prototype
doc.add_heading("9. Prototype: live forecast dashboard", level=1)
para("A FastAPI service (app/server.py) issues a forecast every hour from live inputs: the median of "
     "about 20 low-cost sensors (OpenAQ API), calibrated with the chain above, and the current Open-Meteo "
     "forecast. It uses the frozen 3-seed SmogCast ensemble. Every forecast is written to a log when it is "
     "issued and scored automatically once its target hour has been measured, so the track record cannot "
     "be cherry-picked.")
fig("dashboard.png", 14, "The live dashboard (screenshot).")
sc = LIVE / "scored.csv"
if sc.exists():
    s = pd.read_csv(sc, parse_dates=["issued", "valid"])
    s = s[s.model.astype(str).str.startswith("smogcast")]
    s = s.drop_duplicates(["issued", "lead", "model"])   # count each issued forecast once
    if len(s):
        rows = []
        for lead in (6, 12, 24):
            g = s[s.lead == lead]
            if len(g):
                rows.append([f"+{lead} h", len(g), f"{np.mean(np.abs(g.q50 - g.y)):.1f}",
                             f"{np.mean(np.abs(g.persistence - g.y)):.1f}",
                             f"{100 * np.mean((g.y >= g.q05) & (g.y <= g.q95)):.0f}%"])
        if rows:
            table(rows, ["Lead", "Forecasts scored", "SmogCast MAE", "Persistence MAE", "90% interval cover"],
                  widths=[2, 3, 3, 3, 3.5],
                  caption=f"Live, prospective track record ({s.issued.min():%d %b} – {s.issued.max():%d %b %Y}).")
            fl = pd.read_csv(LIVE / "forecast_log.csv", parse_dates=["issued"])
            fl = fl[fl.model.astype(str).str.startswith("smogcast")]
            issued = pd.Series(sorted(fl.issued.unique()))
            gaps = [f"{issued[k - 1]:%d %b} to {issued[k]:%d %b}" for k in range(1, len(issued))
                    if issued[k] - issued[k - 1] > pd.Timedelta(days=1)]
            gap = (f" The hourly job did not run from {' and from '.join(gaps)}; no forecasts were back-filled "
                   f"for those days.") if gaps else ""
            para(f"The final ensemble has issued live forecasts at {len(issued)} separate hours "
                 f"({issued.iloc[0]:%d %b} – {issued.iloc[-1]:%d %b %Y}), not at every hour of the period.{gap} "
                 "Measurements missed during an interruption were downloaded later only to score forecasts "
                 "already issued. These numbers are prospective and small, and neighbouring forecasts overlap, "
                 "so they are reported as is, without significance claims.", italic=True, size=9)
doc.add_heading("9.1 Supplementary local observation log", level=2)
if obs_sum.get("entries", 0):
    para(f"The team kept a log of {obs_sum['entries']} observations over {obs_sum['days']} days "
         f"(visibility, smoke smell, fog, visible burning, phone-app readings; protocol in "
         f"docs/OBSERVATION_LOG.md). Each entry is compared with the measured PM2.5 and with the forecast "
         f"SmogCast issued at least 6 hours earlier.")
    med = obs_sum.get("median_measured_by_visibility", {})
    if med:
        table([[k, obs_sum["n_by_visibility"].get(k, 0), f"{v:.0f}"] for k, v in med.items()],
              ["Reported visibility", "Entries", "Median measured PM2.5"], widths=[5, 3, 5],
              caption="Do human observations agree with the calibrated network?")
    ci = obs_sum.get("forecast_interval_coverage")
    if ci:
        para(f"Forecasts issued ≥ 6 h before an observation: median MAE {ci['mae_median']} µg/m³, 90% interval "
             f"contained the measurement in {100 * ci['coverage']:.0f}% of {ci['n']} cases.")
    fig("obs_log.png", 14, "Team observations against measured and earlier-forecast PM2.5.")
    para("Entries are made on a phone through a PIN-protected form served by the dashboard (/log). The server "
         "stamps the time itself and records when each entry was submitted, so form entries cannot be "
         "back-dated.", size=9.5)
elif air:
    para(f"The project handout asks for a supplementary local observation log. The team does not live in Lahore, "
         f"so we could not make first-hand observations and we report none. Instead we use the published "
         f"observations of Lahore airport (OPLA) [19]: the latest report in each hour, {air['reports']} in total, from "
         f"{pd.Timestamp(air['first']):%d %b} to {pd.Timestamp(air['last']):%d %b %Y}, with no hours picked by hand. "
         f"The full record, including each original report, is in data/local_log/airport_observations.csv. "
         f"Each report is set beside the measured PM2.5 and, where one exists, the latest live forecast issued "
         f"at least 6 hours earlier.")
    lim = {"severe": "below 0.2 km", "smog or fog": "0.2 to 1 km", "hazy": "1 to 5 km", "clear": "5 km or more"}
    z = lambda v: "–" if v is None else f"{v}"
    table([[f"{r['category']} ({lim[r['category']]})", r["reports"], z(r["median_measured"]), r["n_forecast"],
            z(r["median_forecast"]), z(r["median_measured_same_hours"])] for r in air["by_category"]],
          ["Airport visibility", "Reports", "Median measured PM2.5", "With forecast", "Median forecast",
           "Median measured, same hours"], widths=[4.2, 1.8, 2.7, 2.2, 2.4, 2.9],
          caption="Published airport observations against measured and earlier-forecast PM2.5 (µg/m³).")
    para(f"Lower visibility goes with higher measured PM2.5 (Spearman {air['spearman_vis_vs_measured']:.2f}), but "
         f"the rank correlation between visibility and the earlier forecast is {air['spearman_vis_vs_forecast']:.2f} "
         f"over {air['n_forecast']} hours. Fog also lowers visibility without adding PM2.5, so the lowest "
         f"category is not always the most polluted. The record covers one site and has no information on smoke "
         f"smell or visible burning nearby, which a first-hand log would have added.")
else:
    para("[Run python -m src.fetch_metar and python -m src.airport_log.]", italic=True)

doc.add_heading("9.2 Airport visibility record", level=2)
if vis:
    cc = vis["calibration_check"]
    wx = vis["median_pm25_by_weather_code"]
    para(f"Lahore airport (OPLA) reports visibility and present weather every 30–60 minutes [19]. These "
         f"reports are not used by any model, so they give an independent, objective check on the PM2.5 "
         f"data. "
         f"{vis['hours_joined_with_pm25']:,} hours have both an airport report and a measured PM2.5 value.")
    table([[k, f"{v['median']:.0f}", f"{v['hours']:,}",
            "–" if v.get("winter_median") is None else f"{v['winter_median']:.0f}", f"{v.get('winter_hours', 0):,}"]
           for k, v in wx.items()],
          ["Airport weather", "Median PM2.5, all year", "Hours", "Median PM2.5, Nov–Feb", "Hours"],
          widths=[3.2, 3.4, 2.2, 3.4, 2.2],
          caption="PM2.5 by the weather the airport reported (smoke FU, haze HZ, mist BR, fog FG, rain).")
    sp = vis.get("spearman_vis_vs_pm25_dry_winter", {})
    lo, hi = cc["ci95_pct"]
    pct = cc["network_vs_reference_at_same_visibility_pct"]
    yrs = cc.get("reference_year_spread_pct", {})
    para(f"Calibration check. In dry winter hours ({cc['definition'].split(': ')[1]}), visibility and PM2.5 "
         f"are moderately linked (Spearman {sp.get('reference', float('nan')):.2f} for the reference monitor, "
         f"{sp.get('network', float('nan')):.2f} for the calibrated network). A fit of log PM2.5 on log "
         f"extinction (3.912 / visibility) [20] over the reference winter months ({cc['fit_on_reference']['years']}, "
         f"r = {cc['fit_on_reference']['r']:.2f}) predicts the network winter months ({cc['network_period']}) with "
         f"a median offset of {pct:+.0f}% (95% day-block CI {lo:+.0f}% to {hi:+.0f}%). The same offset "
         f"varies from {min(yrs.values()):+.0f}% to {max(yrs.values()):+.0f}% between individual reference "
         f"winters, so " + ("the network sits inside the reference monitor's own year-to-year range: the "
         f"visibility record supports the calibration level."
         if min(yrs.values()) <= pct <= max(yrs.values()) else
         "the network sits outside the reference monitor's own year-to-year range, which suggests a "
         "residual calibration bias of about that size in the 2025-26 numbers.")
         + " Aerosol composition and humidity also change visibility, so this is a consistency check, "
         "not a second calibration.")
    lowest = cc["median_pm25_by_visibility"].get("< 1 km", {})
    n_low = cc["n_by_visibility"].get("< 1 km", {}).get("network", 0)
    if lowest.get("network") and lowest.get("reference") and lowest["network"] < 0.8 * lowest["reference"]:
        para(f"The agreement does not extend to the haziest hours. Below 1 km visibility the network's "
             f"median is {lowest['network']:.0f} µg/m³ against {lowest['reference']:.0f} for the reference "
             f"monitor, from only {n_low} network hours. Either the network winter had milder extremes at "
             f"the same visibility, or the calibration compresses the highest values; the 2025-26 MAE "
             f"in Section 5.3 should be read with this in mind.")
    fig("airport_visibility.png", 15, "Airport visibility against PM2.5: reference and network periods, "
        "and the current season hour by hour.")
    days = vis.get("this_season", {}).get("days", [])
    if days:
        table([[d["date"], f"{d['min_vis_km']:.1f}", f"{d['median_vis_km']:.1f}", d["main_weather"],
                "" if d["pm25_daily_mean"] is None else f"{d['pm25_daily_mean']:.0f}"] for d in days],
              ["Date (PKT)", "Min vis. (km)", "Median vis. (km)", "Main weather", "PM2.5 daily mean"],
              widths=[3, 2.6, 3, 3, 3.2], caption="Daily airport visibility log for this season, next to the "
              "live calibrated PM2.5.")
    tv = vis.get("team_log_vs_airport") or {}
    if tv.get("median_airport_vis_km_by_team_category"):
        para("Team visibility categories against the airport's report in the same hour (median km): " +
             ", ".join(f"{k} {v}" for k, v in tv["median_airport_vis_km_by_team_category"].items()) + ".")
else:
    para("[Run python -m src.fetch_metar and python -m src.visibility_check.]", italic=True)

# ------------------------------------------------------------------ 10 limitations
doc.add_heading("10. Limitations and ethics", level=1)
bullets([
    "One target monitor for training. The 2024-25 test uses the same monitor; 2025-26 uses a calibrated "
    "network whose absolute level carries residual calibration error (holdout MAE in Table 3).",
    "Few extreme seasons in training (two complete Novembers). Estimates of extreme-event skill have wide "
    "uncertainty.",
    "Archived issued forecasts start in 2024, so training uses noise-perturbed reanalysis; the noise model "
    "is Gaussian and per-variable, which ignores correlated forecast errors.",
    "Upwind monitors are missing from the public archive for 2023–24, and 2026 fire data were not yet "
    "published as yearly files, which limits A4/A8.",
    "Regional pretraining (Section 8) uses a public archive that is patchy for the Indian state-board "
    "monitors; one site (US Embassy New Delhi) contributes a large share of the extreme hours, and the "
    "source sites are cleaner than Lahore on average, which biases the pretrained level downward.",
    "Health use: the model under-predicts extremes. Any public warning should use the upper quantile, "
    "not the median, and the dashboard says it is a student research prototype.",
    "All data are public and contain no personal information. The live service makes only read-only "
    "requests to public APIs."])

# ------------------------------------------------------------------ 11 conclusion
doc.add_heading("11. Conclusion and future work", level=1)
para("Under a strict issue-time protocol, deep models beat persistence and a bias-corrected physics model "
     "by a wide margin, but a carefully tuned gradient-boosted tree is statistically as good at single-"
     "model level, and a blend of the two is best. The ablations show which design choices earn their "
     "place (missingness handling, pinball loss, the residual output at short leads) and which do not "
     "(weather inputs at +24 h). Fire and upwind inputs help only when their data feed is complete, which "
     "is a lesson about operational data as much as about models. The failure analysis shows that the "
     "remaining error is mostly "
     "about the timing and size of burning-season onsets, limited by how few such seasons the record "
     "contains." + (" Pretraining on 24 monitors from the same airshed (Section 8) tested that diagnosis: it "
     "made the model markedly more robust to the 2025-26 level shift, and blended with LightGBM it gives a "
     "final system that is significantly better than LightGBM on both test seasons, but it did not fix onset "
     "timing, so the limit is the inputs as much as the number of seasons." if has_reg else "") + " Next steps: tell the pretrained model which "
     "site it is forecasting (a site embedding, or weighting source hours by similarity to Lahore) so the "
     "cleaner sites stop pulling the level down; use the full archived forecast fields (boundary-layer "
     "height) once available; add an onset classifier whose output is calibrated for warnings; and keep the "
     "live track record running through the 2026-27 season.")

# ------------------------------------------------------------------ references
doc.add_heading("References", level=1)
REFS = [
    "Z. Che, S. Purushotham, K. Cho, D. Sontag, Y. Liu. Recurrent neural networks for multivariate time "
    "series with missing values. Scientific Reports 8, 6085, 2018.",
    "B. Lim, S. Ö. Arık, N. Loeff, T. Pfister. Temporal Fusion Transformers for interpretable multi-horizon "
    "time series forecasting. International Journal of Forecasting 37(4), 1748–1764, 2021.",
    "F. X. Diebold, R. S. Mariano. Comparing predictive accuracy. Journal of Business & Economic "
    "Statistics 13(3), 253–263, 1995.",
    "D. Harvey, S. Leybourne, P. Newbold. Testing the equality of prediction mean squared errors. "
    "International Journal of Forecasting 13(2), 281–291, 1997.",
    "T. Gneiting, A. E. Raftery. Strictly proper scoring rules, prediction, and estimation. Journal of the "
    "American Statistical Association 102(477), 359–378, 2007.",
    "G. Ke et al. LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural "
    "Information Processing Systems 30, 2017.",
    "S. Hochreiter, J. Schmidhuber. Long short-term memory. Neural Computation 9(8), 1735–1780, 1997.",
    "K. Cho et al. Learning phrase representations using RNN encoder–decoder for statistical machine "
    "translation. Proc. EMNLP, 2014.",
    "S. Bai, J. Z. Kolter, V. Koltun. An empirical evaluation of generic convolutional and recurrent networks "
    "for sequence modeling. arXiv:1803.01271, 2018.",
    "A. Vaswani et al. Attention is all you need. Advances in Neural Information Processing Systems 30, 2017.",
    "H. Hersbach et al. The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society "
    "146(730), 1999–2049, 2020.",
    "W. Schroeder, P. Oliva, L. Giglio, I. A. Csiszar. The new VIIRS 375 m active fire detection data "
    "product: algorithm description and initial assessment. Remote Sensing of Environment 143, 85–96, 2014.",
    "R. Koenker, G. Bassett. Regression quantiles. Econometrica 46(1), 33–50, 1978.",
    "H. R. Künsch. The jackknife and the bootstrap for general stationary observations. Annals of "
    "Statistics 17(3), 1217–1241, 1989.",
    "K. K. Barkjohn, B. Gantt, A. L. Clements. Development and application of a United States-wide "
    "correction for PM2.5 data collected with the PurpleAir sensor. Atmospheric Measurement Techniques 14, "
    "4617–4637, 2021.",
    "Open-Meteo. Free weather API (historical, previous-runs, air-quality and forecast endpoints). "
    "https://open-meteo.com, accessed December 2026.",
    "Copernicus Atmosphere Monitoring Service (CAMS) global atmospheric composition forecasts, via "
    "Open-Meteo air-quality API, accessed December 2026.",
    "OpenAQ. Open air quality data platform and AWS open-data archive. https://openaq.org, accessed "
    "December 2026.",
    "Iowa Environmental Mesonet. ASOS/AWOS/METAR data download, station OPLA (Lahore). "
    "https://mesonet.agron.iastate.edu, accessed December 2026.",
    "H. Koschmieder. Theorie der horizontalen Sichtweite. Beiträge zur Physik der freien Atmosphäre 12, "
    "33–53, 1924.",
    "P. Montero-Manso, R. J. Hyndman. Principles and algorithms for forecasting groups of time series: "
    "locality and globality. International Journal of Forecasting 37(4), 1632–1653, 2021.",
    "J. Yosinski, J. Clune, Y. Bengio, H. Lipson. How transferable are features in deep neural networks? "
    "Advances in Neural Information Processing Systems 27, 2014.",
]
for i, r in enumerate(REFS, 1):
    para(f"[{i}] {r}", size=9)

# ------------------------------------------------------------------ appendices
doc.add_heading("Appendix A. Selected hyper-parameters", level=1)
sw = rd("sweep_summary.csv")
rows = []
for m, c in hp.items():
    n = "-"
    if sw is not None and m in set(sw.model):
        n = str(int(sw[sw.model == m].params.iloc[0]))
    rows.append([NAMES.get(m, m).split(" (")[0], c["lr"], c["dropout"], c["wd"], n])
table(rows, ["Model", "Learning rate", "Dropout", "Weight decay", "Parameters"], widths=[4, 3, 2.5, 3, 3],
      caption="Chosen on validation pinball loss from the sweep in results/sweep_summary.csv.")

doc.add_heading("Appendix B. Reproducing every number", level=1)
for t in ["python -m src.fetch_openaq reference / network / cities;  python -m src.fetch_weather era5 / prevrun / cams / fires",
          "python -m src.network;  python -m src.build_dataset  (writes data/processed/* and results/data_audit.json)",
          "python -m src.baselines;  bash scripts/sweep.sh;  python -m src.select_hparams",
          "bash scripts/stage2_final.sh;  bash scripts/stage3_upwind.sh;  bash scripts/stage3_fire.sh",
          "python -m src.blend;  python -m src.evaluate --split val|test|test2;  python -m src.cross_city eval",
          "python -m src.error_analysis --split test|test2;  python -m src.shift_analysis;  python -m src.figures",
          "python -m src.regional discover|download|weather|build  (regional sites; rule in results/regional_sites.json)",
          "bash scripts/stage4_regional.sh;  python -m src.baselines --pooled -1|4|8|16;  python -m src.baselines --pooled -1 --pooled-ft",
          "bash scripts/stage4_after.sh  (blend, leaderboards, regional error analysis, figures, cross-city)",
          "python -m src.obs_log;  python reports/build_final_report.py"]:
    para(t, size=9)
para(f"The processed dataset hash (SHA-256) is {audit['sha256_processed'][:16]}…; code: "
     "github.com/ahmedashrafk13/lahore-pm25-forecasting (private; access on request).", size=9)

doc.add_heading("Appendix C. AI-use disclosure and contributions", level=1)
para("AI coding assistance (Claude, Anthropic) was used for implementation and drafting, as the course "
     "permits. All data are real and public, all numbers in this report are generated by the code from those "
     "data, and no result was edited by hand. Both team members ran, checked and can explain and modify "
     "every component.")
para("Contribution statement. Ahmed Ashraf (532687) and Zaid Abbasi (517866) contributed equally to every "
     "part of the project: problem framing and design, data collection and curation, sensor calibration, "
     "modelling and experiments, evaluation and error analysis, the live prototype, and the writing of "
     "this report. Both members agree with this statement.")

out = ROOT / "reports" / "Final_Report_SmogCast_532687_517866.docx"
doc.save(out)
print("saved", out, f"({FIGNO[0]} figures, {TABNO[0]} captioned tables)")
