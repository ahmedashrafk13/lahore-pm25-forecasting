"""Known pollution-relevant events in Lahore, used ONLY for error analysis (not as model inputs
unless stated). Dates are local (PKT). Sources: Islamic/Hindu calendars and news reports of
government smog measures; every entry is listed in docs/DATASHEET.md."""
import pandas as pd

# Night of fireworks in Pakistan (15 Sha'ban, evening of the given date)
SHAB_E_BARAT = ["2019-04-20", "2020-04-08", "2021-03-28", "2022-03-18", "2023-03-07",
                "2024-02-25", "2025-02-14", "2026-02-03"]
# Diwali (fireworks in Indian Punjab, upwind of Lahore in autumn)
DIWALI = ["2019-10-27", "2020-11-14", "2021-11-04", "2022-10-24", "2023-11-12",
          "2024-10-31", "2025-10-20", "2026-11-08"]
NEW_YEAR_EVE = [f"{y}-12-31" for y in range(2019, 2027)]
EID_UL_ADHA = ["2019-08-12", "2020-07-31", "2021-07-21", "2022-07-10", "2023-06-29",
               "2024-06-17", "2025-06-07", "2026-05-27"]

# Government interventions / anomalies that change the data-generating process
INTERVENTIONS = {
    "2020-03-24/2020-05-09": "COVID-19 lockdown (traffic/industry sharply reduced)",
    "2023-12-16/2023-12-17": "First artificial-rain (cloud seeding) experiment over Lahore",
    "2024-11-07/2024-11-24": "Record smog: schools closed, partial lockdowns, 'green lockdown' zones",
}


def event_frame(index_utc: pd.DatetimeIndex) -> pd.DataFrame:
    """Boolean event flags on an hourly UTC index (an 'event night' = 18:00 PKT .. 06:00 next day)."""
    local = index_utc.tz_convert("Asia/Karachi")
    day = local.normalize().tz_localize(None)
    prev_day = (local - pd.Timedelta(hours=7)).normalize().tz_localize(None)  # night belongs to evening date
    out = pd.DataFrame(index=index_utc)

    def night(dates):
        d = pd.to_datetime(dates)
        return prev_day.isin(d) & ((local.hour >= 18) | (local.hour < 7))

    out["ev_shab_e_barat"] = night(SHAB_E_BARAT)
    out["ev_diwali"] = night(DIWALI)
    out["ev_new_year"] = night(NEW_YEAR_EVE)
    out["ev_eid_adha"] = day.isin(pd.to_datetime(EID_UL_ADHA))
    out["ev_intervention"] = False
    for span in INTERVENTIONS:
        a, b = span.split("/")
        out.loc[(day >= a) & (day <= b), "ev_intervention"] = True
    return out
