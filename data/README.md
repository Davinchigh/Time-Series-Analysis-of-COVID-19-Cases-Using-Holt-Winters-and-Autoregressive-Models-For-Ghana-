# Data

**Source:** WHO COVID-19 Dashboard, global daily data
(https://data.who.int/dashboards/covid19/data), file
`WHO-COVID-19-global-daily-data.csv`. Attribution: "WHO COVID-19 Dashboard". Data are
published by the World Health Organization; see the dashboard for its terms of use
(WHO data are generally made available under CC BY-NC-SA 3.0 IGO).

**Downloaded:** 2026-12-02. Rows kept: `Country_code == "GH"` (Ghana), 2501 daily rows,
2020-01-04 to 2026-11-08, saved as `who_ghana_daily.csv`.

Refresh with `python data/download_who.py` (or `python -m src.run --download`). A refresh
overwrites the file, so update the download date above.

## Columns

| Column | Meaning |
|---|---|
| Date_reported | Date of the WHO report |
| Country_code, Country, WHO_region | ISO code, name and WHO region (GH, Ghana, AFR) |
| New_cases | Cases newly reported that day (blank = nothing reported) |
| Cumulative_cases | Running total of reported cases |
| New_deaths | Deaths newly reported that day (blank = nothing reported) |
| Cumulative_deaths | Running total of reported deaths |

## Reporting caveats

After the early pandemic, reporting moved to a weekly rhythm: most days are blank and
cases arrive in a lump (mostly on Mondays). Daily values therefore mix real zeros with
"no report". The pipeline sums to weekly totals (weeks ending Sunday), counts blank days
as zero and keeps the cumulative total unchanged (172,843 cases).
