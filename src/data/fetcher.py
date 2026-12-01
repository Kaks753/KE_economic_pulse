"""
Data Fetcher Module — Production-grade data loading with caching, validation, and fallbacks.
Sources: World Bank API, KNBS CSV, CBK CSV, local synthetic fallbacks.
"""

from __future__ import annotations

import hashlib
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st
import wbgapi as wb

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parents[3] / "data"
CACHE_TTL = 3600


@dataclass(frozen=True)
class WBIndicator:
    code: str
    name: str
    description: str = ""

    def __str__(self) -> str:
        return f"{self.code} ({self.name})"


WB_INDICATORS: list[WBIndicator] = [
    WBIndicator("NY.GDP.MKTP.KD.ZG", "GDP Growth (%)", "Annual GDP growth rate"),
    WBIndicator("FP.CPI.TOTL.ZG", "Inflation Rate (%)", "Consumer price inflation"),
    WBIndicator("SL.UEM.TOTL.ZS", "Unemployment Rate (%)", "Total unemployment rate"),
    WBIndicator("SI.POV.GINI", "Gini Index (Inequality)", "0=perfect equality, 100=max inequality"),
    WBIndicator("SI.POV.NAHC", "Poverty Headcount Ratio (%)", "Population below national poverty line"),
    WBIndicator("BX.TRF.PWKR.DT.GD.ZS", "Remittances (% of GDP)", "Personal remittances received"),
    WBIndicator("SL.UEM.1524.ZS", "Youth Unemployment (%)", "Unemployment ages 15-24"),
    WBIndicator("IT.CEL.SETS.P2", "Mobile Subscriptions (per 100)", "Mobile cellular subscriptions"),
    WBIndicator("EG.ELC.ACCS.ZS", "Access to Electricity (%)", "Population with electricity access"),
    WBIndicator("SE.ADT.LITR.ZS", "Adult Literacy Rate (%)", "Literacy rate ages 15+"),
    WBIndicator("SP.POP.TOTL", "Total Population", "Total population count"),
    WBIndicator("NY.GDP.PCAP.KD", "GDP per Capita (constant USD)", "GDP per capita (constant 2015 US$)"),
    WBIndicator("NE.EXP.GNFS.ZS", "Exports (% of GDP)", "Exports of goods and services"),
    WBIndicator("NE.IMP.GNFS.ZS", "Imports (% of GDP)", "Imports of goods and services"),
    WBIndicator("GC.DOD.TOTL.GD.ZS", "Government Debt (% of GDP)", "Central government debt"),
    WBIndicator("BN.CAB.XOKA.GD.ZS", "Current Account Balance (% of GDP)", "Current account balance"),
    WBIndicator("FM.LBL.BMNY.GD.ZS", "Broad Money (% of GDP)", "Broad money to GDP ratio"),
]

KENYA_CODE = "KE"
YEAR_RANGE = range(2000, 2024)


class DataFetchError(Exception):
    """Raised when data fetching fails and no fallback available."""

    pass


def _hash_dataframe(df: pd.DataFrame) -> str:
    """Generate deterministic hash of DataFrame for cache invalidation."""
    return hashlib.md5(pd.util.hash_pandas_object(df, index=True).values).hexdigest()[:8]


@st.cache_data(ttl=CACHE_TTL, show_spinner="Fetching World Bank data…")
def fetch_world_bank_data() -> pd.DataFrame:
    """
    Fetch Kenya macro indicators from World Bank API.
    Returns DataFrame with Year as index and indicators as columns.
    Falls back to synthetic data on API failure.
    """
    frames: list[pd.DataFrame] = []

    for indicator in WB_INDICATORS:
        try:
            df = wb.data.DataFrame(
                indicator.code,
                economy=KENYA_CODE,
                time=list(map(str, YEAR_RANGE)),
                numericTimeKeys=True,
            )
            if df.empty:
                logger.warning("Empty response for %s", indicator)
                continue

            df = df.T.reset_index()
            df.columns = ["Year", indicator.name]
            df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
            df = df.dropna(subset=["Year"])
            df["Year"] = df["Year"].astype(int)
            frames.append(df.set_index("Year"))

        except Exception as e:
            logger.warning("Failed to fetch %s: %s", indicator, e)
            continue

    if not frames:
        logger.warning("All WB indicators failed, using synthetic fallback")
        return _synthetic_wb_data()

    combined = pd.concat(frames, axis=1).reset_index()
    combined = combined.rename(columns={"index": "Year"})
    combined = combined.sort_values("Year").reset_index(drop=True)

    _validate_macro_data(combined)
    return combined


def _validate_macro_data(df: pd.DataFrame) -> None:
    """Validate macro data has expected structure and reasonable values."""
    required_cols = {"Year"}
    missing = required_cols - set(df.columns)
    if missing:
        raise DataFetchError(f"Missing required columns: {missing}")

    if df["Year"].duplicated().any():
        raise DataFetchError("Duplicate years in macro data")

    numeric_cols = [c for c in df.columns if c != "Year"]
    for col in numeric_cols:
        if df[col].isna().all():
            logger.warning("Column %s is all NaN", col)


def _synthetic_wb_data() -> pd.DataFrame:
    """Fallback synthetic Kenya macro data (2000-2023) if WB API is down."""
    np.random.seed(42)
    years = list(YEAR_RANGE)
    n = len(years)

    base_gdp = np.random.normal(5.2, 2.8, n)
    base_inflation = np.abs(np.random.normal(8.5, 5.2, n))
    base_unemployment = np.random.normal(11.0, 2.5, n)

    df = pd.DataFrame({
        "Year": years,
        "GDP Growth (%)": np.round(base_gdp, 2),
        "Inflation Rate (%)": np.round(base_inflation, 2),
        "Unemployment Rate (%)": np.round(np.maximum(base_unemployment, 0), 2),
        "Gini Index (Inequality)": np.round(np.random.normal(40.8, 1.5, n), 2),
        "Poverty Headcount Ratio (%)": np.round(np.linspace(52, 33, n) + np.random.normal(0, 2, n), 2),
        "Remittances (% of GDP)": np.round(np.linspace(1.2, 4.8, n) + np.random.normal(0, 0.3, n), 2),
        "Youth Unemployment (%)": np.round(np.random.normal(64.0, 3.5, n), 2),
        "Mobile Subscriptions (per 100)": np.round(np.linspace(5, 120, n), 2),
        "Access to Electricity (%)": np.round(np.linspace(15, 75, n), 2),
        "Adult Literacy Rate (%)": np.round(np.linspace(70, 82, n), 2),
        "Total Population": [int(x) for x in np.linspace(30e6, 56e6, n)],
        "GDP per Capita (constant USD)": np.round(np.linspace(400, 1900, n), 2),
        "Exports (% of GDP)": np.round(np.random.normal(18, 3, n), 2),
        "Imports (% of GDP)": np.round(np.random.normal(28, 4, n), 2),
        "Government Debt (% of GDP)": np.round(np.linspace(38, 72, n), 2),
    })

    logger.info("Using synthetic WB fallback data")
    return df


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_county_data() -> pd.DataFrame:
    """Load Kenya county-level dataset from CSV with validation."""
    csv_path = DATA_DIR / "kenya_county_data.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        logger.info("Loaded county data from CSV: %d rows", len(df))
    else:
        logger.warning("County CSV not found, using embedded fallback")
        df = _embedded_county_data()

    _validate_county_data(df)
    return df


def _validate_county_data(df: pd.DataFrame) -> None:
    required = {"County", "Poverty_Rate", "Population_2019", "Region"}
    missing = required - set(df.columns)
    if missing:
        raise DataFetchError(f"County data missing columns: {missing}")

    if len(df) != 47:
        logger.warning("Expected 47 counties, got %d", len(df))

    if df["Poverty_Rate"].isna().any():
        raise DataFetchError("County poverty rates contain NaN")


def _embedded_county_data() -> pd.DataFrame:
    """Embedded fallback county data (KNBS 2019 Census)."""
    return pd.DataFrame({
        "County": [
            "Nairobi", "Mombasa", "Kisumu", "Nakuru", "Uasin Gishu",
            "Kiambu", "Machakos", "Meru", "Nyeri", "Kisii",
            "Kakamega", "Bungoma", "Kilifi", "Kwale", "Tana River",
            "Garissa", "Wajir", "Mandera", "Turkana", "Marsabit",
            "Isiolo", "Samburu", "West Pokot", "Trans Nzoia", "Baringo",
            "Laikipia", "Nyandarua", "Kirinyaga", "Murang'a", "Embu",
            "Kitui", "Makueni", "Tharaka-Nithi", "Taita Taveta",
            "Lamu", "Kajiado", "Narok", "Bomet", "Kericho",
            "Nandi", "Elgeyo Marakwet", "Vihiga", "Siaya", "Homa Bay",
            "Migori", "Nyamira", "Busia"
        ],
        "Poverty_Rate": [
            17.0, 24.3, 35.6, 20.2, 18.4,
            13.2, 32.4, 27.8, 17.5, 36.1,
            41.5, 38.2, 57.8, 63.1, 73.5,
            68.2, 82.4, 76.3, 79.4, 70.8,
            52.3, 75.4, 68.7, 35.2, 45.6,
            32.8, 30.5, 15.8, 21.4, 18.9,
            52.4, 48.7, 41.2, 45.8,
            48.3, 19.5, 46.3, 38.4, 22.7,
            33.5, 34.2, 39.4, 42.5, 47.3,
            43.5, 34.7, 46.5
        ],
        "Population_2019": [
            4397073, 1208333, 968872, 2162202, 1163186,
            2417735, 1421932, 1545714, 759164, 1266860,
            1867579, 1670570, 1453787, 866820, 315943,
            841353, 781263, 1025756, 926976, 459785,
            268002, 310327, 621241, 990341, 666763,
            518560, 638289, 610411, 1055791, 610091,
            1136187, 987653, 393177, 340671,
            143920, 1107296, 1157873, 857722, 901777,
            885711, 480271, 590013, 993183, 1131950,
            1116436, 605576, 893681
        ],
        "Unemployment_Rate": [
            26.5, 28.3, 31.2, 22.4, 20.8,
            18.9, 24.6, 20.3, 18.7, 29.4,
            33.5, 31.8, 38.2, 42.1, 48.7,
            52.3, 58.4, 62.1, 65.3, 54.8,
            40.2, 56.4, 52.7, 28.6, 37.4,
            29.8, 25.3, 17.5, 19.8, 18.2,
            38.4, 35.6, 32.1, 36.5,
            38.2, 22.5, 38.3, 31.4, 20.6,
            27.4, 28.5, 32.1, 34.5, 38.2,
            36.7, 29.8, 38.5
        ],
        "Mobile_Penetration": [
            98.2, 92.4, 85.3, 88.7, 90.1,
            95.3, 82.4, 79.6, 84.2, 76.8,
            68.4, 72.3, 58.7, 52.3, 38.4,
            45.6, 32.1, 28.7, 25.4, 38.5,
            55.3, 42.7, 38.9, 75.6, 60.4,
            72.8, 80.3, 89.4, 87.2, 86.5,
            54.3, 60.8, 65.4, 62.4,
            58.4, 84.5, 58.7, 62.4, 82.3,
            72.6, 68.4, 70.2, 65.3, 58.4,
            60.7, 64.8, 58.6
        ],
        "Electricity_Access": [
            92.4, 78.3, 68.5, 72.4, 74.5,
            85.6, 62.4, 58.7, 70.4, 55.3,
            45.6, 48.7, 32.4, 28.6, 15.4,
            22.5, 18.3, 12.4, 10.8, 22.4,
            38.4, 24.6, 18.5, 60.4, 42.5,
            65.4, 72.3, 80.4, 78.5, 75.6,
            35.4, 42.3, 48.6, 52.4,
            45.6, 72.4, 40.3, 45.6, 68.4,
            55.3, 52.4, 55.6, 48.3, 42.6,
            45.4, 50.3, 42.5
        ],
        "HDI_Score": [
            0.612, 0.548, 0.504, 0.541, 0.558,
            0.592, 0.489, 0.511, 0.568, 0.473,
            0.422, 0.438, 0.371, 0.328, 0.252,
            0.312, 0.246, 0.218, 0.208, 0.298,
            0.382, 0.278, 0.312, 0.486, 0.398,
            0.478, 0.508, 0.574, 0.552, 0.545,
            0.354, 0.396, 0.428, 0.402,
            0.365, 0.528, 0.384, 0.412, 0.524,
            0.462, 0.448, 0.448, 0.394, 0.352,
            0.378, 0.432, 0.376
        ],
        "Latitude": [
            -1.2921, -4.0435, -0.1022, -0.3031, 0.5143,
            -1.0310, -1.5176, 0.0467, -0.4239, -0.6698,
            0.2827, 0.5635, -3.5107, -4.1745, -0.8300,
            -0.4532, 1.7471, 3.9373, 3.1220, 2.3284,
            0.3556, 1.2156, 1.7474, 1.0566, 0.4920,
            0.3606, -0.1800, -0.6593, -0.7177, -0.5390,
            -1.3667, -1.8033, -0.3000, -3.3167,
            -2.2686, -1.8524, -1.0970, -0.7901, -0.3670,
            0.1827, 0.7742, 0.0822, 0.0612, -0.5265,
            -1.0634, -0.5667, 0.4608
        ],
        "Longitude": [
            36.8219, 39.6682, 34.7617, 36.0800, 35.2698,
            36.8310, 37.2634, 37.6490, 36.9516, 34.7680,
            34.7522, 34.5571, 39.9093, 39.4524, 40.0167,
            39.6467, 40.0624, 41.8569, 35.5984, 37.9947,
            37.5833, 36.9333, 35.1164, 35.0008, 35.9736,
            36.7820, 36.5333, 37.2834, 37.0333, 37.4500,
            38.0107, 37.6226, 37.6500, 38.3667,
            40.9020, 36.7820, 35.8700, 35.3414, 35.2763,
            35.1027, 35.5095, 34.7213, 34.2422, 34.4571,
            34.4734, 34.9333, 34.1115
        ],
        "Region": [
            "Nairobi", "Coast", "Nyanza", "Rift Valley", "Rift Valley",
            "Central", "Eastern", "Eastern", "Central", "Nyanza",
            "Western", "Western", "Coast", "Coast", "Coast",
            "North Eastern", "North Eastern", "North Eastern", "Rift Valley", "Eastern",
            "Eastern", "Rift Valley", "Rift Valley", "Rift Valley", "Rift Valley",
            "Rift Valley", "Central", "Central", "Central", "Eastern",
            "Eastern", "Eastern", "Eastern", "Coast",
            "Coast", "Rift Valley", "Rift Valley", "Rift Valley", "Rift Valley",
            "Rift Valley", "Rift Valley", "Western", "Nyanza", "Nyanza",
            "Nyanza", "Nyanza", "Western"
        ]
    })


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_mobile_money_data() -> pd.DataFrame:
    """Load mobile money & financial inclusion time-series from CSV."""
    csv_path = DATA_DIR / "kenya_mobile_money.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        logger.info("Loaded mobile money data from CSV: %d rows", len(df))
    else:
        logger.warning("Mobile money CSV not found, using embedded fallback")
        df = _embedded_mobile_money_data()

    _validate_mobile_money_data(df)
    return df


def _validate_mobile_money_data(df: pd.DataFrame) -> None:
    required = {"Year", "MPesa_Users_M", "Financial_Inclusion_Pct", "Poverty_Rate_National"}
    missing = required - set(df.columns)
    if missing:
        raise DataFetchError(f"Mobile money data missing columns: {missing}")

    if not df["Year"].is_monotonic_increasing:
        df = df.sort_values("Year").reset_index(drop=True)


def _embedded_mobile_money_data() -> pd.DataFrame:
    """Embedded fallback: CBK Annual Reports + FinAccess surveys (2007-2023)."""
    return pd.DataFrame({
        "Year": list(range(2007, 2024)),
        "MPesa_Agents": [
            450, 2800, 14000, 28000, 50000,
            75000, 96000, 110000, 130000, 144000,
            156000, 168000, 178000, 187000, 198000,
            230000, 287000
        ],
        "MPesa_Users_M": [
            0.1, 2.7, 9.5, 14.0, 17.0,
            19.5, 21.6, 23.4, 25.3, 26.5,
            27.8, 29.0, 31.2, 34.5, 36.7,
            38.9, 41.0
        ],
        "Mobile_Money_Volume_B_KES": [
            3, 100, 438, 1169, 1545,
            2002, 2523, 3104, 3741, 4275,
            4728, 5167, 5564, 6148, 6897,
            7548, 8123
        ],
        "Financial_Inclusion_Pct": [
            26.4, 35.2, 40.5, 46.8, 54.2,
            62.1, 66.7, 67.2, 68.5, 72.4,
            75.3, 75.1, 78.2, 82.9, 83.7,
            84.2, 85.1
        ],
        "Poverty_Rate_National": [
            46.8, 46.0, 44.5, 43.5, 42.7,
            43.4, 41.5, 40.2, 38.6, 36.1,
            35.3, 35.1, 34.6, 33.8, 33.2,
            34.9, 33.5
        ],
        "GDP_Growth": [
            7.0, 0.2, 3.3, 8.4, 6.1,
            4.5, 4.9, 5.7, 5.4, 5.9,
            4.9, 6.3, 6.7, 5.0, -0.3,
            7.5, 4.8
        ],
        "Remittances_B_USD": [
            0.6, 0.6, 0.7, 0.8, 1.0,
            1.2, 1.3, 1.4, 1.5, 1.7,
            2.0, 2.4, 2.7, 3.0, 3.1,
            3.7, 4.2
        ]
    })


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_youth_unemployment_data() -> pd.DataFrame:
    """Load youth unemployment data with contributing factors."""
    csv_path = DATA_DIR / "kenya_youth_unemployment.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = _embedded_youth_unemployment_data()

    return df


def _embedded_youth_unemployment_data() -> pd.DataFrame:
    return pd.DataFrame({
        "Year": list(range(2005, 2024)),
        "Youth_Unemployment_Pct": [
            12.5, 13.1, 13.8, 14.2, 14.9,
            15.4, 15.8, 16.3, 16.8, 17.2,
            17.5, 17.1, 16.6, 16.1, 15.5,
            15.1, 12.2, 15.5, 15.2
        ],
        "GDP_Growth": [
            5.9, 6.5, 7.0, 0.2, 3.3,
            8.4, 6.1, 4.5, 4.9, 5.7,
            5.4, 5.9, 4.9, 6.3, -0.3,
            7.5, 4.8, 5.0, 5.2
        ],
        "University_Enrollment_K": [
            89, 96, 107, 118, 135,
            158, 182, 218, 252, 285,
            311, 338, 362, 384, 399,
            412, 428, 445, 461
        ],
        "FDI_Inflows_B_USD": [
            0.21, 0.51, 0.73, 0.96, 0.14,
            0.40, 0.34, 0.36, 0.51, 0.37,
            0.99, 1.09, 1.44, 1.40, 0.48,
            0.70, 0.54, 0.47, 0.50
        ],
        "Population_M": [
            35.6, 36.8, 37.7, 38.8, 39.8,
            40.9, 42.0, 43.2, 44.4, 45.5,
            46.7, 47.9, 49.2, 50.5, 51.6,
            53.0, 54.0, 55.1, 56.4
        ],
        "Internet_Users_Pct": [
            3.1, 3.5, 8.0, 10.0, 14.0,
            21.0, 28.0, 32.0, 39.0, 43.4,
            45.0, 58.0, 67.3, 72.5, 83.0,
            85.1, 89.4, 90.2, 91.5
        ],
        "Inflation_Rate": [
            9.9, 14.5, 9.8, 26.2, 9.2,
            4.1, 14.0, 9.4, 5.7, 7.0,
            6.9, 8.0, 6.3, 4.7, 5.3,
            6.1, 7.6, 9.2, 7.8
        ]
    })


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_sector_employment_data() -> pd.DataFrame:
    """Load sector-wise employment share data."""
    csv_path = DATA_DIR / "kenya_sector_employment.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = _embedded_sector_employment_data()

    cols = ["Agriculture", "Manufacturing", "ICT_Services", "Finance_Banking",
            "Trade_Retail", "Tourism_Hospitality", "Construction", "Education_Health"]
    if "Other" in df.columns:
        df["Other"] = 100 - df[cols].sum(axis=1)
    return df


def _embedded_sector_employment_data() -> pd.DataFrame:
    years = list(range(2010, 2024))
    return pd.DataFrame({
        "Year": years,
        "Agriculture": [54.2, 53.4, 52.8, 52.1, 51.5, 50.8, 50.2, 49.6, 48.9, 48.2, 47.8, 47.2, 46.9, 46.3],
        "Manufacturing": [7.2, 7.4, 7.5, 7.6, 7.8, 7.9, 8.1, 8.2, 8.3, 8.1, 7.9, 8.2, 8.4, 8.5],
        "ICT_Services": [1.2, 1.5, 1.8, 2.1, 2.5, 2.9, 3.4, 3.8, 4.3, 4.7, 5.1, 5.6, 6.1, 6.8],
        "Finance_Banking": [2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.1, 4.2, 4.4, 4.5, 4.7],
        "Trade_Retail": [12.4, 12.6, 12.8, 13.0, 13.2, 13.5, 13.7, 14.0, 14.2, 14.5, 14.7, 15.0, 15.2, 15.5],
        "Tourism_Hospitality": [3.2, 3.4, 3.5, 3.6, 3.8, 3.9, 4.0, 4.2, 4.3, 3.1, 2.8, 3.5, 3.8, 4.0],
        "Construction": [4.8, 5.0, 5.2, 5.4, 5.6, 5.8, 5.9, 6.0, 6.1, 6.0, 5.8, 6.1, 6.3, 6.5],
        "Education_Health": [5.8, 6.0, 6.2, 6.4, 6.6, 6.8, 7.0, 7.2, 7.4, 7.6, 7.8, 8.0, 8.2, 8.4],
        "Other": [8.8, 8.1, 7.4, 6.8, 5.8, 5.0, 4.1, 3.2, 2.5, 3.7, 3.9, 2.0, 0.6, -0.7]
    })


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_regional_stats() -> pd.DataFrame:
    """Load pre-aggregated regional statistics."""
    csv_path = DATA_DIR / "kenya_regional_stats.csv"

    if csv_path.exists():
        return pd.read_csv(csv_path)

    county = load_county_data()
    return county.groupby("Region").agg(
        Counties=("County", "count"),
        Avg_Poverty=("Poverty_Rate", "mean"),
        Avg_Unemployment=("Unemployment_Rate", "mean"),
        Avg_Mobile=("Mobile_Penetration", "mean"),
        Avg_Electricity=("Electricity_Access", "mean"),
        Avg_HDI=("HDI_Score", "mean"),
        Total_Population=("Population_2019", "sum"),
    ).round(2).reset_index()


def get_all_data() -> dict[str, pd.DataFrame]:
    """Load all datasets with unified error handling."""
    return {
        "macro": fetch_world_bank_data(),
        "county": load_county_data(),
        "mobile_money": load_mobile_money_data(),
        "youth_unemp": load_youth_unemployment_data(),
        "sector_employ": load_sector_employment_data(),
        "regional": load_regional_stats(),
    }


def refresh_all_caches() -> None:
    """Clear all Streamlit cache entries for data functions."""
    st.cache_data.clear()
    logger.info("All data caches cleared")