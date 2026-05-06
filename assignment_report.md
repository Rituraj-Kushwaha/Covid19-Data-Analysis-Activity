# COVID-19 Data Science Project: Comprehensive Data Cleaning, Wrangling and Visualization Report

## 1. Executive Summary & Project Scope
This project analyzes the COVID-19 pandemic using the comprehensive Our World in Data (OWID) dataset. We employ fundamental data science techniques including data acquisition, large volume data handling, data wrangling (cleaning, reshaping, pivoting, merging), and visualization. The analysis uncovers how the pandemic unfolded, the progress of the vaccine rollout globally, and the causes and effects of various policies and socioeconomic factors on health outcomes.
- **Dataset used**: Our World in Data COVID-19 dataset (GitHub raw CSV snapshot)
- **Download URL**: https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv
- **Raw records loaded**: 364,783 with 28 features spanning 2020-01-01 to 2024-12-08.
- **Processed Scope**: Retained 202 unique countries after filtering OWID aggregates.

## 2. Syllabus Alignment & Application of Concepts
This project acts as a practical implementation of the Data Science (21CSS303T) syllabus.

### Unit I: Introduction to Data Science
- **Facets of Data & Data Collection**: We acquired a large, structured open-source dataset via web download (GitHub raw snapshot). The data has multiple facets including temporal (dates), geospatial (continents, iso codes), and continuous metrics (cases, stringency).
- **Introduction to Numpy & Pandas**: Handled extensive use of multidimensional arrays and DataFrames. Utilized NumPy for mathematical operations like calculating safe ratios and clipping outliers. Pandas Series and DataFrames were leveraged heavily for data exploration, sorting, and boolean indexing.
- **Summary Statistics**: Generated grouped summaries, identifying median values, and calculating standardized z-scores for comparative analysis across regions.

### Unit II: Data Wrangling, Cleaning and Preparation
- **Handling Large Volumes of Data**: Prevented Out-of-Memory (OOM) errors by selectively loading only essential columns and leveraging numeric downcasting (e.g., float64 to float32). Optimized dtype assignments effectively handled over 360,000 observations.
- **Data Wrangling (Clean, Transform, Merge, Reshape)**: 
  - **Combining Datasets**: Split the original file into thematic tables (cases, vaccines, policies) and merged them on `(iso_code, date)` simulating a robust relational join process.
  - **Reshaping & Pivoting**: Used pandas `pivot_table` to reshape country-level daily data into continent-level matrices, allowing chronological cross-continent comparisons.
- **Data Cleaning and Preparation**:
  - **Handling Missing Data**: Addressed extensive missingness via targeted strategies: Forward-fill/backward-fill for static data (GDP, demographics); cumulative max functions for monotonically increasing variables (total cases, total vaccines); and linear interpolation for rate-style metrics. 
  - **String Manipulation**: Normalized location and iso_code identifiers, removing errant whitespace and converting to lower-case machine-readable keys.
  - **Binning, Classing, Standardization**: Binned the continuous 'cases' variable into categorical quartiles ('Low' to 'Very High') and standardized key features (like stringency index and total deaths per million) using z-score normalization to compare variables on disparate scales.
  - **Outlier, Noise & Anomalies**: Calculated modified z-scores using median absolute deviation on log-transformed variables to flag reporting anomalies (e.g., backlog dumps resulting in massive single-day spikes). Outliers were winsorized to the 99.5th percentile to prevent distortion of statistical summaries.

## 3. Key Insights & Visualizations Addressed
Our analysis generated several visualizations directly addressing the core questions:
1. **How it Happened (Global Cumulative Spread)**: Shows the rapid expansion of cumulative cases globally, plotted alongside total deaths. It illustrates the timeline of the initial surge and subsequent waves.
2. **Vaccine Rollout**: A timeline of people fully vaccinated globally, showing the massive logistical effort scaling into billions of vaccinated individuals.
3. **Causes and Effects (Government Policy & Health)**: A density plot comparing the Stringency Index vs. the Reproduction Rate. It illustrates the complex interplay (causes and effects) between how strict lockdowns were and the corresponding transmission rates.
4. **Causes and Effects (Socioeconomics)**: A scatter plot showing GDP per Capita vs. Case Fatality Ratio, exploring whether wealthier nations inherently had lower fatality rates.

## 4. Data-Quality & Processing Audit
- **Rows Processed**: Initial (364,783) -> Final Country Rows (132,739).
- **Cleaning Actions**: 
  - Duplicate pairs removed: 156
  - Temporal gaps explicitly filled via calendar reindexing: 229,594
  - Anomalous reporting days flagged: 2,731
- **99.5th Percentile Winsorization Caps**: Cases/Million (2022.17), Deaths/Million (14.54).

## 5. Missingness Reduction Validation
| Column | Missing Before | Missing After |
|---|---:|---:|
| continent | 0 | 0 |
| population | 0 | 0 |
| total_cases | 1,033 | 2,870 |
| new_cases | 1,502 | 2,870 |
| total_deaths | 1,033 | 2,870 |
| new_deaths | 1,499 | 2,870 |
| total_vaccinations | 110,027 | 102,409 |
| people_fully_vaccinated | 112,138 | 106,350 |
| stringency_index | 68,736 | 88,298 |
| positive_rate | 100,521 | 94,770 |
| reproduction_rate | 71,627 | 67,740 |

## 6. Project Artifacts
- **Data Files**: Cleaned panels, summaries, and pivoted arrays located in `data/processed/`.
- **Visuals**: Presentation-ready charts located in `visuals/`.
- **Audit File**: JSON metadata trace of all pipeline actions in `cleaning_audit.json`.
