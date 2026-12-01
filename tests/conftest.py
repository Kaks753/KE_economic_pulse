"""
Pytest configuration and shared fixtures.
"""

import pytest
import numpy as np
import pandas as pd


@pytest.fixture
def sample_macro_data() -> pd.DataFrame:
    """Sample macro-economic data for testing."""
    np.random.seed(42)
    years = list(range(2000, 2024))
    n = len(years)
    return pd.DataFrame({
        "Year": years,
        "GDP Growth (%)": np.round(np.random.normal(5.2, 2.8, n), 2),
        "Inflation Rate (%)": np.round(np.abs(np.random.normal(8.5, 5.2, n)), 2),
        "Unemployment Rate (%)": np.round(np.maximum(np.random.normal(11.0, 2.5, n), 0), 2),
        "Gini Index (Inequality)": np.round(np.random.normal(40.8, 1.5, n), 2),
        "Poverty Headcount Ratio (%)": np.round(np.linspace(52, 33, n) + np.random.normal(0, 2, n), 2),
        "Remittances (% of GDP)": np.round(np.linspace(1.2, 4.8, n) + np.random.normal(0, 0.3, n), 2),
    })


@pytest.fixture
def sample_county_data() -> pd.DataFrame:
    """Sample county data for testing."""
    return pd.DataFrame({
        "County": ["Nairobi", "Mombasa", "Kisumu", "Turkana", "Wajir"],
        "Poverty_Rate": [17.0, 24.3, 35.6, 79.4, 82.4],
        "Population_2019": [4397073, 1208333, 968872, 926976, 781263],
        "Unemployment_Rate": [26.5, 28.3, 31.2, 65.3, 58.4],
        "Mobile_Penetration": [98.2, 92.4, 85.3, 25.4, 32.1],
        "Electricity_Access": [92.4, 78.3, 68.5, 10.8, 18.3],
        "HDI_Score": [0.612, 0.548, 0.504, 0.208, 0.246],
        "Latitude": [-1.2921, -4.0435, -0.1022, 3.1220, 1.7471],
        "Longitude": [36.8219, 39.6682, 34.7617, 35.5984, 40.0624],
        "Region": ["Nairobi", "Coast", "Nyanza", "Rift Valley", "North Eastern"],
    })


@pytest.fixture
def sample_mobile_money_data() -> pd.DataFrame:
    """Sample mobile money data for testing."""
    return pd.DataFrame({
        "Year": list(range(2007, 2024)),
        "MPesa_Agents": [450, 2800, 14000, 28000, 50000, 75000, 96000, 110000, 130000, 144000, 156000, 168000, 178000, 187000, 198000, 230000, 287000],
        "MPesa_Users_M": [0.1, 2.7, 9.5, 14.0, 17.0, 19.5, 21.6, 23.4, 25.3, 26.5, 27.8, 29.0, 31.2, 34.5, 36.7, 38.9, 41.0],
        "Mobile_Money_Volume_B_KES": [3, 100, 438, 1169, 1545, 2002, 2523, 3104, 3741, 4275, 4728, 5167, 5564, 6148, 6897, 7548, 8123],
        "Financial_Inclusion_Pct": [26.4, 35.2, 40.5, 46.8, 54.2, 62.1, 66.7, 67.2, 68.5, 72.4, 75.3, 75.1, 78.2, 82.9, 83.7, 84.2, 85.1],
        "Poverty_Rate_National": [46.8, 46.0, 44.5, 43.5, 42.7, 43.4, 41.5, 40.2, 38.6, 36.1, 35.3, 35.1, 34.6, 33.8, 33.2, 34.9, 33.5],
        "GDP_Growth": [7.0, 0.2, 3.3, 8.4, 6.1, 4.5, 4.9, 5.7, 5.4, 5.9, 4.9, 6.3, 6.7, 5.0, -0.3, 7.5, 4.8],
        "Remittances_B_USD": [0.6, 0.6, 0.7, 0.8, 1.0, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0, 2.4, 2.7, 3.0, 3.1, 3.7, 4.2],
    })


@pytest.fixture
def sample_youth_unemployment_data() -> pd.DataFrame:
    """Sample youth unemployment data for testing."""
    return pd.DataFrame({
        "Year": list(range(2005, 2024)),
        "Youth_Unemployment_Pct": [12.5, 13.1, 13.8, 14.2, 14.9, 15.4, 15.8, 16.3, 16.8, 17.2, 17.5, 17.1, 16.6, 16.1, 15.5, 15.1, 12.2, 15.5, 15.2],
        "GDP_Growth": [5.9, 6.5, 7.0, 0.2, 3.3, 8.4, 6.1, 4.5, 4.9, 5.7, 5.4, 5.9, 4.9, 6.3, -0.3, 7.5, 4.8, 5.0, 5.2],
        "University_Enrollment_K": [89, 96, 107, 118, 135, 158, 182, 218, 252, 285, 311, 338, 362, 384, 399, 412, 428, 445, 461],
        "FDI_Inflows_B_USD": [0.21, 0.51, 0.73, 0.96, 0.14, 0.40, 0.34, 0.36, 0.51, 0.37, 0.99, 1.09, 1.44, 1.40, 0.48, 0.70, 0.54, 0.47, 0.50],
        "Population_M": [35.6, 36.8, 37.7, 38.8, 39.8, 40.9, 42.0, 43.2, 44.4, 45.5, 46.7, 47.9, 49.2, 50.5, 51.6, 53.0, 54.0, 55.1, 56.4],
        "Internet_Users_Pct": [3.1, 3.5, 8.0, 10.0, 14.0, 21.0, 28.0, 32.0, 39.0, 43.4, 45.0, 58.0, 67.3, 72.5, 83.0, 85.1, 89.4, 90.2, 91.5],
        "Inflation_Rate": [9.9, 14.5, 9.8, 26.2, 9.2, 4.1, 14.0, 9.4, 5.7, 7.0, 6.9, 8.0, 6.3, 4.7, 5.3, 6.1, 7.6, 9.2, 7.8],
    })


@pytest.fixture
def all_sample_data(
    sample_macro_data,
    sample_county_data,
    sample_mobile_money_data,
    sample_youth_unemployment_data,
) -> dict[str, pd.DataFrame]:
    """All sample data combined."""
    return {
        "macro": sample_macro_data,
        "county": sample_county_data,
        "mobile_money": sample_mobile_money_data,
        "youth_unemp": sample_youth_unemployment_data,
        "sector_employ": pd.DataFrame(),  # Empty for now
        "regional": pd.DataFrame(),
    }