# Supplementary local observation log

The handout asks for a supplementary local observation log. It is a ground-truth record kept by
the team in Lahore. The project uses it in two ways:

1. **As a sanity check on the sensor data.** Do the calibrated network values agree with what a
   person in Lahore actually saw and smelled?
2. **As a qualitative test of the forecast.** For every entry, `src/obs_log.py` finds the forecast
   SmogCast issued **at least 6 hours earlier** for that hour. It then checks whether that forecast
   called the conditions you recorded.

**Every row must be a real observation made by one of us at the stated time and place.** Never
back-fill entries from memory or from the dashboard. A fabricated log is academic misconduct, and
the viva will ask about it. Missing days are fine; just leave them out.

## How to fill it in

Open `data/local_log/observation_log.csv` in Excel and add one row per observation. Aim for 2–3
rows per day (morning, afternoon, late evening) between now and 26 December.

| Column | What to write | Allowed values |
|---|---|---|
| `date_local` | Date in Pakistan time | `2026-12-07` |
| `time_local` | Time in Pakistan time (24 h) | `08:30` |
| `observer` | Who recorded it | `Ahmed` or `Zaid` |
| `area` | Neighbourhood | e.g. `Johar Town`, `Gulberg`, `NUST hostel` (when away, write the city) |
| `visibility` | How far you can see clearly | `clear` (>5 km), `hazy` (1–5 km), `smog` (<1 km, grey/brown), `severe` (<200 m) |
| `smoke_smell` | Burning smell outdoors? | `yes` / `no` |
| `fog` | White, wet fog (not smog)? | `yes` / `no` |
| `burning_seen` | Visible burning (crop, rubbish, tyres) nearby? | `yes` / `no` |
| `own_reading_pm25` | Optional: a PM2.5 number you read yourself | number, or leave blank |
| `own_reading_source` | Where the number came from | e.g. `IQAir app, Gulberg station`, `home purifier display` |
| `notes` | Anything unusual | e.g. `fireworks wedding nearby`, `rain at 7 am`, `eyes burning` |

Example row (format only; it is not a real observation):

```
2026-12-07,08:30,Ahmed,Johar Town,smog,yes,no,no,,,"thick haze at sunrise, sun barely visible"
```

Only Lahore entries are scored against the forecast. If one of you is in Islamabad (NUST H-12),
still record it: those rows are used for the cross-city discussion.

## Running the analysis

```
.venv/Scripts/python -m src.obs_log
```

It writes `results/obs_log_joined.csv` (each entry next to the measured PM2.5 and the forecast)
and `results/obs_log_summary.json`. Once there are at least 5 entries, it also draws
`reports/figures/obs_log.png`. The final report builder picks these up automatically.
