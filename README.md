# COVID-19 Data Analysis Activity

This repository contains an end-to-end COVID-19 data analysis project built on the Our World in Data (OWID) dataset. The work focuses on practical data science skills from data acquisition and cleaning to transformation, anomaly handling, reporting, and visualization.

It was prepared as a course activity and documents how the pandemic evolved globally, how vaccination coverage changed over time, and how policy and socioeconomic indicators relate to reported outcomes.

## Project Snapshot

- **Dataset source:** OWID COVID-19 GitHub snapshot
- **Coverage window:** 2020-01-01 to 2024-12-08
- **Raw rows loaded:** 364,783
- **Countries retained after filtering OWID aggregates:** 202
- **Core outputs:** cleaned country-level panel, continent summaries, audit JSON, markdown report, DOCX report, and 17 charts
- **Main themes:** spread of COVID-19, vaccine rollout, missing-data treatment, anomaly detection, and cross-country comparison

## What The Pipeline Does

- Selects only the columns needed from the OWID CSV to keep memory use manageable.
- Filters out OWID aggregate rows and keeps country-level observations.
- Normalizes identifiers and removes duplicate `(iso_code, date)` records.
- Reindexes each country against a full daily calendar to expose and fill time gaps.
- Cleans cumulative series with forward fill and cumulative max logic.
- Interpolates rate-style indicators such as `stringency_index`, `positive_rate`, and `reproduction_rate`.
- Flags reporting anomalies with modified z-scores and caps extreme values through winsorization.
- Produces cleaned datasets, summary tables, validation audit files, and presentation-ready visuals.

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- python-docx

## Featured Visuals

### Global pandemic trend

<p align="center">
  <img src="visuals/global_cumulative_spread.png" alt="Global cumulative spread of COVID-19 cases and deaths" width="48%">
  <img src="visuals/global_monthly_cases_deaths_trend.png" alt="Global monthly COVID-19 cases and deaths trend" width="48%">
</p>

### Vaccination story

<p align="center">
  <img src="visuals/global_vaccine_rollout.png" alt="Global vaccine rollout timeline" width="48%">
  <img src="visuals/continent_vaccination_coverage.png" alt="Continent vaccination coverage comparison" width="48%">
</p>

### Comparative and explanatory analysis

<p align="center">
  <img src="visuals/stringency_vs_reproduction.png" alt="Stringency index versus reproduction rate" width="48%">
  <img src="visuals/gdp_vs_cfr_scatter.png" alt="GDP per capita versus case fatality ratio" width="48%">
</p>

### Country and continent patterns

<p align="center">
  <img src="visuals/continent_monthly_case_trends.png" alt="Monthly new cases by continent" width="48%">
  <img src="visuals/vaccination_vs_death_burden_scatter.png" alt="Vaccination coverage versus death burden across countries" width="48%">
</p>

More generated charts are available in [`visuals/`](visuals).

## Key Results From The Cleaning Audit

| Metric | Value |
|---|---:|
| Aggregate rows removed | 11,143 |
| Duplicate country-date rows removed | 156 |
| Calendar gaps inserted | 229,594 |
| Anomaly rows flagged | 2,731 |
| 99.5th percentile cap for new cases per million | 2022.17 |
| 99.5th percentile cap for new deaths per million | 14.54 |

The detailed missingness comparison and syllabus-aligned explanation are available in [`assignment_report.md`](assignment_report.md).

## Repository Structure

```text
COVID/
|-- covid_cleaning_pipeline.py
|-- create_docx_report.py
|-- requirements.txt
|-- README.md
|-- assignment_report.md
|-- data/
|   |-- raw/
|   `-- processed/
|-- report/
|-- visuals/
`-- syllabus_text/
```

## Generated Artifacts

- [`assignment_report.md`](assignment_report.md): the main written summary of the project and syllabus mapping
- [`report/Detailed_Final_Project_Report_FrontPage.docx`](report/Detailed_Final_Project_Report_FrontPage.docx): formatted Word report
- `data/processed/`: cleaned outputs and the processing audit JSON
- `visuals/`: charts produced by the pipeline

## How To Run

1. Create and activate a virtual environment.
2. Install the project dependencies:

```bash
pip install -r requirements.txt
```

3. Run the main analysis pipeline:

```bash
python covid_cleaning_pipeline.py
```

4. Optionally generate the formatted Word report:

```bash
python create_docx_report.py
```

## Notes On Data Files

- The raw OWID CSV is **not committed** to GitHub to keep the repository lightweight.
- If `data/raw/owid-covid-data.csv` is missing, the pipeline now downloads it automatically from the OWID GitHub snapshot.
- Processed CSV outputs are ignored in git because they are large generated artifacts.

## Dataset Note

This project uses the OWID GitHub-published CSV snapshot:

- Source: `https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv`
- OWID notes that GitHub-published dataset mirrors stopped receiving updates on **August 19, 2024**, so this repository should be treated as a reproducible academic snapshot rather than a live production feed.
