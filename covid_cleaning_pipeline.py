from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

import matplotlib
import numpy as np
import pandas as pd


matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "data" / "raw" / "owid-covid-data.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORT_PATH = BASE_DIR / "assignment_report.md"
VISUALS_DIR = BASE_DIR / "visuals"

SOURCE_NAME = "Our World in Data COVID-19 dataset (GitHub raw CSV snapshot)"
SOURCE_URL = (
    "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/"
    "owid-covid-data.csv"
)
SOURCE_NOTE = (
    "The CSV was downloaded from GitHub raw for speed and zero-auth access. "
    "OWID documents that GitHub-published datasets stopped receiving updates on "
    "August 19, 2024, so the GitHub mirror should be treated as a convenient "
    "assignment snapshot rather than the preferred source for current production work."
)

UNIT_I_TOPICS = [
    "Open-data acquisition from an external source",
    "Exploration using Pandas Series and DataFrames",
    "Sorting, reindexing, and label alignment",
    "Summary statistics and grouped analysis",
]

UNIT_II_TOPICS = [
    "Handling large-volume data with selective column loading and dtype optimization",
    "Combining and merging thematic tables",
    "Handling missing data with forward fill, interpolation, and audit flags",
    "Data transformation using derived epidemiological indicators",
    "String manipulation for key normalization",
    "Reshaping and pivoting for continent-level matrices",
    "Summarizing, binning, classification, and standardization",
    "Flagging outliers, noise, and reporting anomalies",
]

ID_COLUMNS = ["iso_code", "continent", "location", "date", "population"]
CASE_COLUMNS = [
    "total_cases",
    "new_cases",
    "total_deaths",
    "new_deaths",
    "total_cases_per_million",
    "new_cases_per_million",
    "total_deaths_per_million",
    "new_deaths_per_million",
]
VACCINATION_COLUMNS = [
    "total_vaccinations",
    "people_vaccinated",
    "people_fully_vaccinated",
    "new_vaccinations",
    "people_fully_vaccinated_per_hundred",
]
POLICY_COLUMNS = [
    "stringency_index",
    "reproduction_rate",
    "positive_rate",
    "total_tests",
]
STATIC_COLUMNS = [
    "population_density",
    "median_age",
    "gdp_per_capita",
    "hospital_beds_per_thousand",
    "life_expectancy",
    "human_development_index",
]
MISSINGNESS_TRACK_COLUMNS = [
    "continent",
    "population",
    "total_cases",
    "new_cases",
    "total_deaths",
    "new_deaths",
    "total_vaccinations",
    "people_fully_vaccinated",
    "stringency_index",
    "positive_rate",
    "reproduction_rate",
]
CUMULATIVE_COLUMNS = [
    "total_cases",
    "total_deaths",
    "total_vaccinations",
    "people_vaccinated",
    "people_fully_vaccinated",
    "total_tests",
]
RATE_IMPUTE_COLUMNS = ["stringency_index", "positive_rate", "reproduction_rate"]
STANDARDIZE_COLUMNS = [
    "total_cases_per_million_clean",
    "total_deaths_per_million_clean",
    "people_fully_vaccinated_per_hundred_clean",
    "stringency_index_clean",
]


def ensure_dirs() -> None:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)


def last_valid(series: pd.Series):
    non_null = series.dropna()
    return non_null.iloc[-1] if not non_null.empty else np.nan


def downcast_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    for column in df.select_dtypes(include=["float64"]).columns:
        df[column] = pd.to_numeric(df[column], downcast="float")
    for column in df.select_dtypes(include=["int64"]).columns:
        df[column] = pd.to_numeric(df[column], downcast="integer")
    return df


def safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
    multiplier: float = 1.0,
) -> pd.Series:
    numerator = numerator.astype("float64")
    denominator = denominator.astype("float64")
    result = np.where(
        numerator.notna() & denominator.notna() & (denominator > 0),
        (numerator / denominator) * multiplier,
        np.nan,
    )
    return pd.Series(result, index=numerator.index, dtype="float64")


def zscore(series: pd.Series) -> pd.Series:
    values = series.astype("float64")
    std = values.std(ddof=0, skipna=True)
    if pd.isna(std) or std == 0:
        return pd.Series(np.nan, index=series.index, dtype="float64")
    return pd.Series((values - values.mean(skipna=True)) / std, index=series.index)


def modified_zscore(series: pd.Series) -> pd.Series:
    values = series.astype("float64")
    if values.notna().sum() == 0:
        return pd.Series(np.zeros(len(series), dtype="float64"), index=series.index)
    median = values.median(skipna=True)
    mad = (values - median).abs().median(skipna=True)
    if pd.isna(mad) or mad == 0:
        return pd.Series(np.zeros(len(series), dtype="float64"), index=series.index)
    return 0.6745 * (values - median) / mad


def interpolate_group(series: pd.Series) -> pd.Series:
    numeric = series.astype("float64")
    if numeric.notna().sum() == 0:
        return pd.Series(np.nan, index=series.index, dtype="float64")
    return numeric.interpolate(limit_direction="both")


def ensure_raw_dataset() -> None:
    if RAW_PATH.exists():
        return
    try:
        print(f"Raw dataset not found. Downloading from {SOURCE_URL} ...")
        urlretrieve(SOURCE_URL, RAW_PATH)
    except URLError as exc:
        raise RuntimeError(
            "Unable to download the OWID dataset automatically. "
            f"Please download it manually and place it at {RAW_PATH}."
        ) from exc


def load_dataset() -> pd.DataFrame:
    ensure_raw_dataset()
    usecols = sorted(
        set(
            ID_COLUMNS
            + CASE_COLUMNS
            + VACCINATION_COLUMNS
            + POLICY_COLUMNS
            + STATIC_COLUMNS
        )
    )
    return pd.read_csv(
        RAW_PATH,
        usecols=usecols,
        parse_dates=["date"],
        low_memory=False,
    )


def normalize_and_filter(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    audit = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "raw_date_min": str(df["date"].min().date()),
        "raw_date_max": str(df["date"].max().date()),
    }

    df = df.dropna(subset=["iso_code", "location", "date"]).copy()
    df["iso_code"] = df["iso_code"].astype("string").str.strip()
    df["location"] = df["location"].astype("string").str.replace(
        r"\s+", " ", regex=True
    ).str.strip()
    df["continent"] = df["continent"].astype("string").str.replace(
        r"\s+", " ", regex=True
    ).str.strip()
    df["location_key"] = (
        df["location"]
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )

    rows_before_country_filter = len(df)
    df = df.loc[~df["iso_code"].str.startswith("OWID_")].copy()
    audit["aggregate_rows_removed"] = int(rows_before_country_filter - len(df))
    audit["country_rows_after_filter"] = int(len(df))
    audit["country_count"] = int(df["iso_code"].nunique())

    duplicate_rows = int(df.duplicated(subset=["iso_code", "date"]).sum())
    df = (
        df.sort_values(["iso_code", "date"])
        .drop_duplicates(subset=["iso_code", "date"], keep="last")
        .reset_index(drop=True)
    )
    audit["duplicates_removed"] = duplicate_rows
    audit["missing_before"] = {
        column: int(df[column].isna().sum()) for column in MISSINGNESS_TRACK_COLUMNS
    }
    audit["negative_raw_new_cases"] = int((df["new_cases"] < 0).fillna(False).sum())
    audit["negative_raw_new_deaths"] = int((df["new_deaths"] < 0).fillna(False).sum())
    return df, audit


def build_thematic_frame(df: pd.DataFrame) -> pd.DataFrame:
    id_df = df[
        ["iso_code", "date", "location", "continent", "population", "location_key"]
    ]
    cases_df = df[["iso_code", "date"] + CASE_COLUMNS]
    vaccination_df = df[["iso_code", "date"] + VACCINATION_COLUMNS]
    policy_df = df[["iso_code", "date"] + POLICY_COLUMNS]

    meta_columns = ["iso_code", "location", "continent", "population"] + STATIC_COLUMNS
    meta_df = (
        df[meta_columns]
        .sort_values(["iso_code"])
        .groupby("iso_code", as_index=False)
        .agg({column: last_valid for column in meta_columns if column != "iso_code"})
    )

    merged = id_df.merge(cases_df, on=["iso_code", "date"], how="left")
    merged = merged.merge(vaccination_df, on=["iso_code", "date"], how="left")
    merged = merged.merge(policy_df, on=["iso_code", "date"], how="left")
    merged = merged.merge(meta_df, on="iso_code", how="left", suffixes=("", "_meta"))

    for column in ["location", "continent", "population"] + STATIC_COLUMNS:
        meta_column = f"{column}_meta"
        if meta_column in merged.columns:
            merged[column] = merged[column].combine_first(merged[meta_column])
            merged = merged.drop(columns=meta_column)

    return merged.drop_duplicates(subset=["iso_code", "date"]).reset_index(drop=True)


def reindex_calendar(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    pieces: list[pd.DataFrame] = []
    inserted_rows = 0
    fill_columns = ["location", "continent", "population", "location_key"] + STATIC_COLUMNS

    for iso_code, group in df.sort_values(["iso_code", "date"]).groupby(
        "iso_code", sort=False
    ):
        group = group.sort_values("date")
        full_range = pd.date_range(group["date"].min(), group["date"].max(), freq="D")
        indexed_group = group.set_index("date")
        reindexed = indexed_group.reindex(full_range)
        reindexed.index.name = "date"
        reindexed["calendar_gap_filled"] = (
            ~reindexed.index.isin(indexed_group.index)
        ).astype("int8")
        inserted_rows += int(reindexed["calendar_gap_filled"].sum())
        reindexed["iso_code"] = iso_code
        for column in fill_columns:
            if column in reindexed.columns:
                reindexed[column] = reindexed[column].ffill().bfill()
        pieces.append(reindexed.reset_index())

    calendar_df = pd.concat(pieces, ignore_index=True).rename(columns={"index": "date"})
    return calendar_df, inserted_rows


def clean_measurements(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.sort_values(["iso_code", "date"]).copy()

    for column in [
        "total_cases",
        "total_deaths",
        "total_vaccinations",
        "people_fully_vaccinated",
        "stringency_index",
        "positive_rate",
        "reproduction_rate",
    ]:
        cleaned[f"{column}_was_missing"] = cleaned[column].isna().astype("int8")

    for column in STATIC_COLUMNS + ["population"]:
        cleaned[column] = cleaned.groupby("iso_code")[column].transform(
            lambda series: series.ffill().bfill()
        )

    for column in CUMULATIVE_COLUMNS:
        cleaned[f"{column}_clean"] = cleaned.groupby("iso_code")[column].transform(
            lambda series: series.ffill().cummax()
        )

    vaccinated_from_percentage = (
        cleaned["people_fully_vaccinated_per_hundred"].astype("float64") / 100.0
    ) * cleaned["population"].astype("float64")
    cleaned["people_fully_vaccinated_clean"] = cleaned[
        "people_fully_vaccinated_clean"
    ].combine_first(vaccinated_from_percentage)

    for column in RATE_IMPUTE_COLUMNS:
        cleaned[f"{column}_clean"] = cleaned.groupby("iso_code")[column].transform(
            interpolate_group
        )

    grouped = cleaned.groupby("iso_code")

    cleaned["new_cases_clean"] = grouped["total_cases_clean"].diff()
    cleaned["new_cases_clean"] = cleaned["new_cases_clean"].where(
        cleaned["new_cases_clean"].notna(), cleaned["total_cases_clean"]
    )
    cleaned["new_cases_clean"] = cleaned["new_cases_clean"].clip(lower=0)

    cleaned["new_deaths_clean"] = grouped["total_deaths_clean"].diff()
    cleaned["new_deaths_clean"] = cleaned["new_deaths_clean"].where(
        cleaned["new_deaths_clean"].notna(), cleaned["total_deaths_clean"]
    )
    cleaned["new_deaths_clean"] = cleaned["new_deaths_clean"].clip(lower=0)

    cleaned["new_vaccinations_clean"] = grouped["total_vaccinations_clean"].diff()
    cleaned["new_vaccinations_clean"] = cleaned["new_vaccinations_clean"].where(
        cleaned["new_vaccinations_clean"].notna(), cleaned["total_vaccinations_clean"]
    )
    cleaned["new_vaccinations_clean"] = cleaned["new_vaccinations_clean"].clip(lower=0)

    cleaned["total_cases_per_million_clean"] = cleaned[
        "total_cases_per_million"
    ].combine_first(
        safe_ratio(cleaned["total_cases_clean"], cleaned["population"], 1_000_000)
    )
    cleaned["new_cases_per_million_clean"] = cleaned["new_cases_per_million"].combine_first(
        safe_ratio(cleaned["new_cases_clean"], cleaned["population"], 1_000_000)
    )
    cleaned["total_deaths_per_million_clean"] = cleaned[
        "total_deaths_per_million"
    ].combine_first(
        safe_ratio(cleaned["total_deaths_clean"], cleaned["population"], 1_000_000)
    )
    cleaned["new_deaths_per_million_clean"] = cleaned[
        "new_deaths_per_million"
    ].combine_first(
        safe_ratio(cleaned["new_deaths_clean"], cleaned["population"], 1_000_000)
    )
    cleaned["people_fully_vaccinated_per_hundred_clean"] = cleaned[
        "people_fully_vaccinated_per_hundred"
    ].combine_first(
        safe_ratio(cleaned["people_fully_vaccinated_clean"], cleaned["population"], 100)
    )
    cleaned["case_fatality_ratio"] = safe_ratio(
        cleaned["total_deaths_clean"], cleaned["total_cases_clean"], 1.0
    )
    cleaned["tests_per_case_clean"] = safe_ratio(
        cleaned["total_tests_clean"], cleaned["total_cases_clean"], 1.0
    )
    return cleaned


def add_outlier_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    flagged = df.copy()
    flagged["new_cases_log_per_million"] = np.log1p(
        flagged["new_cases_per_million_clean"].clip(lower=0)
    )
    flagged["new_deaths_log_per_million"] = np.log1p(
        flagged["new_deaths_per_million_clean"].clip(lower=0)
    )

    flagged["new_cases_outlier_score"] = (
        flagged.groupby("iso_code")["new_cases_log_per_million"]
        .transform(modified_zscore)
        .astype("float32")
    )
    flagged["new_deaths_outlier_score"] = (
        flagged.groupby("iso_code")["new_deaths_log_per_million"]
        .transform(modified_zscore)
        .astype("float32")
    )

    case_cap = float(flagged["new_cases_per_million_clean"].dropna().quantile(0.995))
    death_cap = float(flagged["new_deaths_per_million_clean"].dropna().quantile(0.995))
    flagged["reporting_anomaly_flag"] = (
        (flagged["new_cases_outlier_score"].abs() > 3.5)
        | (flagged["new_deaths_outlier_score"].abs() > 3.5)
        | (flagged["new_cases_per_million_clean"] > case_cap)
        | (flagged["new_deaths_per_million_clean"] > death_cap)
        | (flagged["new_cases"] < 0).fillna(False)
        | (flagged["new_deaths"] < 0).fillna(False)
    ).astype("int8")

    flagged["new_cases_per_million_winsorized"] = flagged[
        "new_cases_per_million_clean"
    ].clip(upper=case_cap)
    flagged["new_deaths_per_million_winsorized"] = flagged[
        "new_deaths_per_million_clean"
    ].clip(upper=death_cap)

    outlier_audit = {
        "anomaly_rows_flagged": int(flagged["reporting_anomaly_flag"].sum()),
        "new_cases_per_million_cap_99_5_pct": case_cap,
        "new_deaths_per_million_cap_99_5_pct": death_cap,
    }
    return flagged, outlier_audit


def build_country_summary(df: pd.DataFrame) -> pd.DataFrame:
    latest = (
        df.sort_values(["iso_code", "date"])
        .groupby("iso_code", as_index=False)
        .tail(1)
        .copy()
    )

    ranked_cases = latest["total_cases_per_million_clean"].fillna(
        latest["total_cases_per_million_clean"].median()
    ).rank(method="first")
    latest["case_burden_bin"] = pd.qcut(
        ranked_cases,
        q=4,
        labels=["Low", "Moderate", "High", "Very High"],
    ).astype("string")
    latest["vaccination_coverage_band"] = pd.cut(
        latest["people_fully_vaccinated_per_hundred_clean"],
        bins=[-np.inf, 25, 50, 75, np.inf],
        labels=["Very Low", "Low", "Moderate", "High"],
    ).astype("string")

    for column in STANDARDIZE_COLUMNS:
        latest[f"{column}_zscore"] = zscore(latest[column]).astype("float32")

    ordered_columns = [
        "iso_code",
        "location",
        "continent",
        "date",
        "population",
        "total_cases_clean",
        "new_cases_clean",
        "total_deaths_clean",
        "new_deaths_clean",
        "total_cases_per_million_clean",
        "total_deaths_per_million_clean",
        "people_fully_vaccinated_per_hundred_clean",
        "stringency_index_clean",
        "positive_rate_clean",
        "reproduction_rate_clean",
        "case_fatality_ratio",
        "case_burden_bin",
        "vaccination_coverage_band",
    ] + [f"{column}_zscore" for column in STANDARDIZE_COLUMNS]
    return latest[ordered_columns].sort_values(
        ["total_cases_clean", "total_deaths_clean"], ascending=[False, False]
    )


def build_continent_outputs(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    continent_daily = (
        df.dropna(subset=["continent"])
        .groupby(["date", "continent"], as_index=False)
        .agg(
            population=("population", "sum"),
            total_cases_clean=("total_cases_clean", "sum"),
            new_cases_clean=("new_cases_clean", "sum"),
            total_deaths_clean=("total_deaths_clean", "sum"),
            new_deaths_clean=("new_deaths_clean", "sum"),
            people_fully_vaccinated_clean=("people_fully_vaccinated_clean", "sum"),
        )
    )
    continent_daily["people_fully_vaccinated_per_hundred_clean"] = safe_ratio(
        continent_daily["people_fully_vaccinated_clean"],
        continent_daily["population"],
        100,
    )

    cases_pivot = (
        continent_daily.pivot_table(
            index="date",
            columns="continent",
            values="new_cases_clean",
            aggfunc="sum",
        )
        .sort_index()
        .reset_index()
    )
    deaths_pivot = (
        continent_daily.pivot_table(
            index="date",
            columns="continent",
            values="new_deaths_clean",
            aggfunc="sum",
        )
        .sort_index()
        .reset_index()
    )

    aligned_cases, aligned_deaths = cases_pivot.set_index("date").align(
        deaths_pivot.set_index("date"),
        join="outer",
        axis=0,
    )
    continent_cfr_pivot = aligned_deaths.divide(
        aligned_cases.replace(0, np.nan)
    ).reset_index()

    return continent_daily, cases_pivot, continent_cfr_pivot


def build_combined_summary(
    country_summary: pd.DataFrame,
    continent_daily: pd.DataFrame,
) -> pd.DataFrame:
    continent_latest = (
        continent_daily.sort_values(["continent", "date"])
        .groupby("continent", as_index=False)
        .tail(1)
        .copy()
    )
    continent_latest["summary_level"] = "continent"
    continent_latest["entity"] = continent_latest["continent"]
    continent_latest["iso_code"] = pd.NA
    continent_latest["case_burden_bin"] = pd.NA
    continent_latest["vaccination_coverage_band"] = pd.NA
    continent_latest["case_fatality_ratio"] = safe_ratio(
        continent_latest["total_deaths_clean"],
        continent_latest["total_cases_clean"],
        1.0,
    )

    country_entity_summary = country_summary.copy()
    country_entity_summary["summary_level"] = "country"
    country_entity_summary["entity"] = country_entity_summary["location"]

    country_entity_summary = country_entity_summary[
        [
            "summary_level",
            "entity",
            "iso_code",
            "date",
            "total_cases_clean",
            "new_cases_clean",
            "total_deaths_clean",
            "new_deaths_clean",
            "people_fully_vaccinated_per_hundred_clean",
            "case_fatality_ratio",
            "case_burden_bin",
            "vaccination_coverage_band",
        ]
    ]
    country_entity_summary = country_entity_summary.astype(
        {
            "summary_level": "string",
            "entity": "string",
            "iso_code": "string",
            "case_burden_bin": "string",
            "vaccination_coverage_band": "string",
        }
    )

    continent_entity_summary = continent_latest[
        [
            "summary_level",
            "entity",
            "iso_code",
            "date",
            "total_cases_clean",
            "new_cases_clean",
            "total_deaths_clean",
            "new_deaths_clean",
            "people_fully_vaccinated_per_hundred_clean",
            "case_fatality_ratio",
            "case_burden_bin",
            "vaccination_coverage_band",
        ]
    ]
    continent_entity_summary = continent_entity_summary.astype(
        {
            "summary_level": "string",
            "entity": "string",
            "iso_code": "string",
            "case_burden_bin": "string",
            "vaccination_coverage_band": "string",
        }
    )

    return pd.concat(
        [country_entity_summary, continent_entity_summary],
        ignore_index=True,
        sort=False,
    )


def build_missingness_after(df: pd.DataFrame) -> dict:
    after_columns = {
        "continent": "continent",
        "population": "population",
        "total_cases": "total_cases_clean",
        "new_cases": "new_cases_clean",
        "total_deaths": "total_deaths_clean",
        "new_deaths": "new_deaths_clean",
        "total_vaccinations": "total_vaccinations_clean",
        "people_fully_vaccinated": "people_fully_vaccinated_clean",
        "stringency_index": "stringency_index_clean",
        "positive_rate": "positive_rate_clean",
        "reproduction_rate": "reproduction_rate_clean",
    }
    return {
        raw_name: int(df[clean_name].isna().sum())
        for raw_name, clean_name in after_columns.items()
    }


def write_outputs(
    cleaned_df: pd.DataFrame,
    country_summary: pd.DataFrame,
    continent_daily: pd.DataFrame,
    cases_pivot: pd.DataFrame,
    continent_cfr_pivot: pd.DataFrame,
    combined_summary: pd.DataFrame,
    audit: dict,
) -> None:
    cleaned_df.to_csv(PROCESSED_DIR / "covid_country_daily_cleaned.csv", index=False)
    country_summary.to_csv(PROCESSED_DIR / "covid_country_latest_summary.csv", index=False)
    continent_daily.to_csv(PROCESSED_DIR / "covid_continent_daily_summary.csv", index=False)
    cases_pivot.to_csv(PROCESSED_DIR / "covid_continent_new_cases_pivot.csv", index=False)
    continent_cfr_pivot.to_csv(
        PROCESSED_DIR / "covid_continent_case_fatality_pivot.csv",
        index=False,
    )
    combined_summary.to_csv(PROCESSED_DIR / "covid_combined_entity_summary.csv", index=False)
    with (PROCESSED_DIR / "cleaning_audit.json").open("w", encoding="utf-8") as file_handle:
        json.dump(audit, file_handle, indent=2)


def create_visualizations(
    cleaned_df: pd.DataFrame,
    country_summary: pd.DataFrame,
    continent_daily: pd.DataFrame,
    audit: dict,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    continent_colors = {
        "Africa": "#2a9d8f",
        "Asia": "#e76f51",
        "Europe": "#457b9d",
        "North America": "#8d99ae",
        "Oceania": "#f4a261",
        "South America": "#264653",
    }

    missing_columns = list(audit["missing_before"].keys())
    before_vals = [audit["missing_before"][column] for column in missing_columns]
    after_vals = [audit["missing_after"][column] for column in missing_columns]
    fig, ax = plt.subplots(figsize=(12, 6))
    positions = np.arange(len(missing_columns))
    width = 0.38
    ax.bar(
        positions - width / 2,
        before_vals,
        width=width,
        label="Before Cleaning",
        color="#d95f02",
    )
    ax.bar(
        positions + width / 2,
        after_vals,
        width=width,
        label="After Cleaning",
        color="#1b9e77",
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(missing_columns, rotation=35, ha="right")
    ax.set_ylabel("Missing Values")
    ax.set_title("COVID-19 Missingness Reduction After Cleaning")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "missingness_before_after.png", dpi=220)
    plt.close(fig)

    top10 = country_summary.nlargest(10, "total_cases_clean").sort_values("total_cases_clean")
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(top10["location"], top10["total_cases_clean"] / 1e6, color="#4c78a8")
    ax.set_xlabel("Total Cases Clean (Millions)")
    ax.set_ylabel("Country")
    ax.set_title("Top 10 Countries by Total COVID-19 Cases")
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "top10_total_cases.png", dpi=220)
    plt.close(fig)

    latest_continent = (
        continent_daily.sort_values(["continent", "date"])
        .groupby("continent", as_index=False)
        .tail(1)
        .sort_values("people_fully_vaccinated_per_hundred_clean")
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        latest_continent["continent"],
        latest_continent["people_fully_vaccinated_per_hundred_clean"],
        color="#2a9d8f",
    )
    ax.set_xlabel("People Fully Vaccinated per Hundred")
    ax.set_ylabel("Continent")
    ax.set_title("Latest Continent-Level Vaccination Coverage")
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "continent_vaccination_coverage.png", dpi=220)
    plt.close(fig)

    dated_cleaned = cleaned_df.copy()
    dated_cleaned["date"] = pd.to_datetime(dated_cleaned["date"])
    latest_country_factors = (
        dated_cleaned.sort_values(["iso_code", "date"])
        .groupby("iso_code", as_index=False)
        .tail(1)
        .copy()
    )
    global_monthly = (
        dated_cleaned.groupby(dated_cleaned["date"].dt.to_period("M"))
        .agg(
            new_cases_clean=("new_cases_clean", "sum"),
            new_deaths_clean=("new_deaths_clean", "sum"),
        )
        .reset_index()
    )
    global_monthly["date"] = global_monthly["date"].dt.to_timestamp()
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(
        global_monthly["date"],
        global_monthly["new_cases_clean"] / 1e6,
        color="#457b9d",
        linewidth=2.2,
    )
    axes[0].set_ylabel("New Cases (Millions)")
    axes[0].set_title("Global Monthly COVID-19 Cases Trend")
    axes[1].plot(
        global_monthly["date"],
        global_monthly["new_deaths_clean"] / 1e3,
        color="#e63946",
        linewidth=2.2,
    )
    axes[1].set_ylabel("New Deaths (Thousands)")
    axes[1].set_xlabel("Month")
    axes[1].set_title("Global Monthly COVID-19 Deaths Trend")
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "global_monthly_cases_deaths_trend.png", dpi=220)
    plt.close(fig)

    continent_monthly = continent_daily.copy()
    continent_monthly["date"] = pd.to_datetime(continent_monthly["date"])
    continent_monthly["month"] = continent_monthly["date"].dt.to_period("M")
    continent_monthly = (
        continent_monthly.groupby(["month", "continent"], as_index=False)
        .agg(new_cases_clean=("new_cases_clean", "sum"))
    )
    continent_monthly["date"] = continent_monthly["month"].dt.to_timestamp()
    continent_pivot = continent_monthly.pivot(
        index="date", columns="continent", values="new_cases_clean"
    ).sort_index()
    fig, ax = plt.subplots(figsize=(12, 6))
    for continent_name in continent_pivot.columns:
        ax.plot(
            continent_pivot.index,
            continent_pivot[continent_name] / 1e6,
            linewidth=2,
            label=continent_name,
            color=continent_colors.get(continent_name),
        )
    ax.set_ylabel("Monthly New Cases (Millions)")
    ax.set_xlabel("Month")
    ax.set_title("Monthly New Cases by Continent")
    ax.legend(ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "continent_monthly_case_trends.png", dpi=220)
    plt.close(fig)

    scatter_df = country_summary.dropna(
        subset=[
            "people_fully_vaccinated_per_hundred_clean",
            "total_deaths_per_million_clean",
            "total_cases_per_million_clean",
            "continent",
        ]
    ).copy()
    fig, ax = plt.subplots(figsize=(11, 7))
    for continent_name, group in scatter_df.groupby("continent"):
        marker_size = np.clip(group["total_cases_per_million_clean"] / 1200, 20, 220)
        ax.scatter(
            group["people_fully_vaccinated_per_hundred_clean"],
            group["total_deaths_per_million_clean"],
            s=marker_size,
            alpha=0.65,
            label=continent_name,
            color=continent_colors.get(continent_name, "#555555"),
            edgecolors="white",
            linewidths=0.5,
        )
    for _, row in scatter_df.nlargest(5, "total_deaths_per_million_clean").iterrows():
        ax.annotate(
            row["location"],
            (
                row["people_fully_vaccinated_per_hundred_clean"],
                row["total_deaths_per_million_clean"],
            ),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_xlabel("People Fully Vaccinated per Hundred")
    ax.set_ylabel("Total Deaths per Million")
    ax.set_title("Vaccination Coverage vs Death Burden Across Countries")
    ax.legend(ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "vaccination_vs_death_burden_scatter.png", dpi=220)
    plt.close(fig)

    def plot_death_factor_scatter(
        x_column: str,
        x_label: str,
        title: str,
        filename: str,
    ) -> None:
        factor_df = latest_country_factors.dropna(
            subset=[x_column, "total_deaths_per_million_clean", "continent"]
        ).copy()
        fig, ax = plt.subplots(figsize=(11, 7))
        for continent_name, group in factor_df.groupby("continent"):
            marker_size = np.clip(group["total_cases_per_million_clean"] / 1500, 18, 180)
            ax.scatter(
                group[x_column],
                group["total_deaths_per_million_clean"],
                s=marker_size,
                alpha=0.65,
                label=continent_name,
                color=continent_colors.get(continent_name, "#555555"),
                edgecolors="white",
                linewidths=0.5,
            )
        for _, row in factor_df.nlargest(4, "total_deaths_per_million_clean").iterrows():
            ax.annotate(
                row["location"],
                (row[x_column], row["total_deaths_per_million_clean"]),
                fontsize=8,
                xytext=(4, 4),
                textcoords="offset points",
            )
        ax.set_xlabel(x_label)
        ax.set_ylabel("Total Deaths per Million")
        ax.set_title(title)
        ax.legend(ncol=3, frameon=True)
        fig.tight_layout()
        fig.savefig(VISUALS_DIR / filename, dpi=220)
        plt.close(fig)

    plot_death_factor_scatter(
        "median_age",
        "Median Age",
        "Median Age vs COVID Death Burden (Association View)",
        "death_driver_median_age_scatter.png",
    )
    plot_death_factor_scatter(
        "hospital_beds_per_thousand",
        "Hospital Beds per Thousand",
        "Hospital Capacity vs COVID Death Burden (Association View)",
        "death_driver_hospital_beds_scatter.png",
    )
    plot_death_factor_scatter(
        "people_fully_vaccinated_per_hundred_clean",
        "People Fully Vaccinated per Hundred",
        "Vaccination Coverage vs COVID Death Burden (Association View)",
        "death_driver_vaccination_scatter.png",
    )
    plot_death_factor_scatter(
        "positive_rate_clean",
        "Positive Rate",
        "Test Positivity vs COVID Death Burden (Association View)",
        "death_driver_positive_rate_scatter.png",
    )

    boxplot_df = country_summary.dropna(
        subset=["continent", "total_cases_per_million_clean"]
    ).copy()
    ordered_continents = sorted(boxplot_df["continent"].dropna().unique().tolist())
    boxplot_series = [
        boxplot_df.loc[
            boxplot_df["continent"] == continent_name, "total_cases_per_million_clean"
        ].astype("float64")
        for continent_name in ordered_continents
    ]
    fig, ax = plt.subplots(figsize=(11, 6))
    bp = ax.boxplot(
        boxplot_series,
        orientation="horizontal",
        patch_artist=True,
        tick_labels=ordered_continents,
        showfliers=False,
    )
    for patch, continent_name in zip(bp["boxes"], ordered_continents):
        patch.set_facecolor(continent_colors.get(continent_name, "#bdbdbd"))
        patch.set_alpha(0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Total Cases per Million (log scale)")
    ax.set_ylabel("Continent")
    ax.set_title("Distribution of Country Case Burden by Continent")
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "continent_case_burden_boxplot.png", dpi=220)
    plt.close(fig)

    anomaly_df = (
        dated_cleaned.groupby("location", as_index=False)["reporting_anomaly_flag"]
        .sum()
        .rename(columns={"reporting_anomaly_flag": "anomaly_count"})
    )
    anomaly_df = anomaly_df.loc[anomaly_df["anomaly_count"] > 0]
    anomaly_top = anomaly_df.nlargest(15, "anomaly_count").sort_values("anomaly_count")
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(anomaly_top["location"], anomaly_top["anomaly_count"], color="#e76f51")
    ax.set_xlabel("Flagged Anomaly Rows")
    ax.set_ylabel("Country")
    ax.set_title("Top Countries by Reporting Anomaly Count")
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "top_anomaly_countries.png", dpi=220)
    plt.close(fig)

    heatmap_columns = [
        "total_cases_per_million_clean",
        "total_deaths_per_million_clean",
        "people_fully_vaccinated_per_hundred_clean",
        "stringency_index_clean",
        "positive_rate_clean",
        "reproduction_rate_clean",
        "case_fatality_ratio",
    ]
    corr = country_summary[heatmap_columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(heatmap_columns)))
    ax.set_yticks(np.arange(len(heatmap_columns)))
    ax.set_xticklabels(heatmap_columns, rotation=40, ha="right")
    ax.set_yticklabels(heatmap_columns)
    for row_idx in range(len(heatmap_columns)):
        for col_idx in range(len(heatmap_columns)):
            value = corr.iloc[row_idx, col_idx]
            ax.text(
                col_idx,
                row_idx,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.55 else "black",
                fontsize=8,
            )
    ax.set_title("Correlation Heatmap of Cleaned Indicators")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "key_indicator_correlation_heatmap.png", dpi=220)
    plt.close(fig)

    # Graph 1: How it happened (Global cumulative cases and deaths over time)
    global_daily = dated_cleaned.groupby("date").agg(
        total_cases_clean=("total_cases_clean", "sum"),
        total_deaths_clean=("total_deaths_clean", "sum")
    ).reset_index()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(global_daily["date"], global_daily["total_cases_clean"] / 1e6, label="Total Cases (Millions)", color="#e76f51", linewidth=2)
    ax.set_ylabel("Total Cases (Millions)", color="#e76f51")
    ax2 = ax.twinx()
    ax2.plot(global_daily["date"], global_daily["total_deaths_clean"] / 1e6, label="Total Deaths (Millions)", color="#264653", linewidth=2)
    ax2.set_ylabel("Total Deaths (Millions)", color="#264653")
    ax.set_xlabel("Date")
    ax.set_title("How it Happened: Global Cumulative Spread of COVID-19")
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "global_cumulative_spread.png", dpi=220)
    plt.close(fig)

    # Graph 2: Vaccine Rollout (Global cumulative vaccinations)
    global_vax_daily = dated_cleaned.groupby("date").agg(
        people_fully_vaccinated_clean=("people_fully_vaccinated_clean", "sum")
    ).reset_index()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(global_vax_daily["date"], global_vax_daily["people_fully_vaccinated_clean"] / 1e9, label="Fully Vaccinated (Billions)", color="#2a9d8f", linewidth=2.5)
    ax.set_ylabel("People Fully Vaccinated (Billions)")
    ax.set_xlabel("Date")
    ax.set_title("Global Vaccine Rollout Timeline")
    ax.fill_between(global_vax_daily["date"], global_vax_daily["people_fully_vaccinated_clean"] / 1e9, color="#2a9d8f", alpha=0.3)
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "global_vaccine_rollout.png", dpi=220)
    plt.close(fig)

    # Graph 3: Causes/Effects (GDP per capita vs Case Fatality Ratio)
    effects_df = latest_country_factors.dropna(subset=["gdp_per_capita", "case_fatality_ratio", "continent"]).copy()
    fig, ax = plt.subplots(figsize=(11, 7))
    for continent_name, group in effects_df.groupby("continent"):
        ax.scatter(
            group["gdp_per_capita"],
            group["case_fatality_ratio"],
            alpha=0.7,
            label=continent_name,
            color=continent_colors.get(continent_name, "#555555"),
            edgecolors="white",
            s=80
        )
    ax.set_xscale("log")
    ax.set_xlabel("GDP per Capita (Log Scale)")
    ax.set_ylabel("Case Fatality Ratio")
    ax.set_title("Economic Effects/Causes: GDP per Capita vs Case Fatality Ratio")
    ax.legend(title="Continent", frameon=True)
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "gdp_vs_cfr_scatter.png", dpi=220)
    plt.close(fig)

    # Graph 4: Causes (Stringency Index vs Reproduction Rate)
    # Using a 2D density or hexbin to handle many daily records
    causes_df = dated_cleaned.dropna(subset=["stringency_index_clean", "reproduction_rate_clean"]).copy()
    fig, ax = plt.subplots(figsize=(10, 8))
    hb = ax.hexbin(
        causes_df["stringency_index_clean"],
        causes_df["reproduction_rate_clean"],
        gridsize=40,
        cmap="YlOrRd",
        bins='log'
    )
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("Log count of country-days")
    ax.set_xlabel("Stringency Index (Policy Strictness)")
    ax.set_ylabel("Reproduction Rate (R0)")
    ax.set_title("Causes/Effects: Government Stringency vs Reproduction Rate")
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / "stringency_vs_reproduction.png", dpi=220)
    plt.close(fig)


def write_report(audit: dict) -> None:
    missing_lines = [
        "| Column | Missing Before | Missing After |",
        "|---|---:|---:|",
    ]
    for column in MISSINGNESS_TRACK_COLUMNS:
        missing_lines.append(
            f"| {column} | {audit['missing_before'][column]:,} | "
            f"{audit['missing_after'][column]:,} |"
        )
    missing_table = "\n".join(missing_lines)

    report = f"""# COVID-19 Data Science Project: Comprehensive Data Cleaning, Wrangling and Visualization Report

## 1. Executive Summary & Project Scope
This project analyzes the COVID-19 pandemic using the comprehensive Our World in Data (OWID) dataset. We employ fundamental data science techniques including data acquisition, large volume data handling, data wrangling (cleaning, reshaping, pivoting, merging), and visualization. The analysis uncovers how the pandemic unfolded, the progress of the vaccine rollout globally, and the causes and effects of various policies and socioeconomic factors on health outcomes.
- **Dataset used**: {SOURCE_NAME}
- **Download URL**: {SOURCE_URL}
- **Raw records loaded**: {audit['raw_rows']:,} with {audit['raw_columns']:,} features spanning {audit['raw_date_min']} to {audit['raw_date_max']}.
- **Processed Scope**: Retained {audit['country_count']:,} unique countries after filtering OWID aggregates.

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
- **Rows Processed**: Initial ({audit['raw_rows']:,}) -> Final Country Rows ({audit['country_rows_after_filter']:,}).
- **Cleaning Actions**: 
  - Duplicate pairs removed: {audit['duplicates_removed']:,}
  - Temporal gaps explicitly filled via calendar reindexing: {audit['calendar_gaps_inserted']:,}
  - Anomalous reporting days flagged: {audit['anomaly_rows_flagged']:,}
- **99.5th Percentile Winsorization Caps**: Cases/Million ({audit['new_cases_per_million_cap_99_5_pct']:.2f}), Deaths/Million ({audit['new_deaths_per_million_cap_99_5_pct']:.2f}).

## 5. Missingness Reduction Validation
{missing_table}

## 6. Project Artifacts
- **Data Files**: Cleaned panels, summaries, and pivoted arrays located in `data/processed/`.
- **Visuals**: Presentation-ready charts located in `visuals/`.
- **Audit File**: JSON metadata trace of all pipeline actions in `cleaning_audit.json`.
"""

    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    raw_df = load_dataset()
    filtered_df, audit = normalize_and_filter(raw_df)
    thematic_df = build_thematic_frame(filtered_df)
    calendar_df, inserted_rows = reindex_calendar(thematic_df)
    audit["calendar_gaps_inserted"] = int(inserted_rows)

    cleaned_df = clean_measurements(calendar_df)
    cleaned_df, outlier_audit = add_outlier_features(cleaned_df)
    cleaned_df = downcast_dataframe(cleaned_df)

    country_summary = build_country_summary(cleaned_df)
    continent_daily, cases_pivot, continent_cfr_pivot = build_continent_outputs(
        cleaned_df
    )
    combined_summary = build_combined_summary(country_summary, continent_daily)

    audit["missing_after"] = build_missingness_after(cleaned_df)
    audit.update(outlier_audit)

    write_outputs(
        cleaned_df,
        country_summary,
        continent_daily,
        cases_pivot,
        continent_cfr_pivot,
        combined_summary,
        audit,
    )
    create_visualizations(cleaned_df, country_summary, continent_daily, audit)
    write_report(audit)

    print("Pipeline completed successfully.")
    print(f"Processed files written to: {PROCESSED_DIR}")
    print(f"Assignment report written to: {REPORT_PATH}")
    print(f"Visual outputs written to: {VISUALS_DIR}")


if __name__ == "__main__":
    main()
