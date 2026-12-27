# Supplementary local observation log

> **Status, 24 Dec 2026:** the team does not live in Lahore, so there are no first-hand entries. The report
> uses the published Lahore airport observations instead (`python -m src.airport_log` ->
> `data/local_log/airport_observations.csv`) and says so. Never copy those rows into
> `observation_log.csv`, which is only for things a team member saw. The rest of this page describes
> the first-hand form, which is built but unused.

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

## How to fill it in: the phone form (recommended)

1. On the laptop, start the dashboard:
   `.venv/Scripts/python -m uvicorn app.server:app --host 0.0.0.0 --port 8000`
   The first time, Windows may ask whether Python may use the network. Allow it on **private** networks only.
2. Find the laptop's Wi-Fi address with `ipconfig` (the "IPv4 Address", e.g. `192.168.1.23`).
3. On a phone on the **same Wi-Fi**, open `http://<that address>:8000/log`. Add it to the home screen.
4. Tap the answers and enter the PIN. The PIN is the `LOG_PIN` line in the project's `.env` file;
   it is not in the repository. The phone remembers the PIN, observer and area after the first entry.

The server stamps the date and time itself (Pakistan time). The only adjustment allowed is "observed
15/30/60/120 minutes ago", for when you note it after coming indoors. Each row also stores
`logged_at_utc`, the moment it was submitted, so it is visible when an entry was made. Entries made
through the form therefore cannot be back-dated. The form writes to `data/local_log/observation_log.csv`.

## Or: edit the CSV by hand

If the laptop is off, write the observation down at the time (with the time) and type it into
`data/local_log/observation_log.csv` later. Leave `logged_at_utc` empty for these rows.

Aim for 2–3 rows per day (morning, afternoon, late evening) between now and 26 December.

### Columns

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
| `logged_at_utc` | Filled by the phone form | leave empty when typing rows by hand |

Example row (format only; it is not a real observation):

```
2026-12-07,08:30,Ahmed,Johar Town,smog,yes,no,no,,,"thick haze at sunrise, sun barely visible",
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

## The airport's record alongside yours

Lahore airport (OPLA) reports visibility and weather (smoke, haze, mist, fog) every 30–60 minutes.
`python -m src.fetch_metar` downloads those reports and `python -m src.visibility_check` sets them
beside the measured PM2.5 and beside your entries (`results/visibility_check.json`,
`reports/figures/airport_visibility.png`). The airport record is objective and needs no input from
us, so it carries the visibility evidence on days when nobody logs an observation. It does not
replace your entries: smell and visible burning are only in your log.
