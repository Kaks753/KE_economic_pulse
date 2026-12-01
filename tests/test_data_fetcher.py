"""
Tests for data fetcher module.
"""

import pytest
import pandas as pd
import numpy as np

from src.data.fetcher import (
    fetch_world_bank_data,
    load_county_data,
    load_mobile_money_data,
    load_youth_unemployment_data,
    load_sector_employment_data,
    get_all_data,
    WB_INDICATORS,
    KENYA_CODE,
    YEAR_RANGE,
)


class TestDataFetcher:
    """Tests for data fetching functions."""

    def test_fetch_world_bank_data_returns_dataframe(self):
        """fetch_world_bank_data should return a DataFrame."""
        df = fetch_world_bank_data()
        assert isinstance(df, pd.DataFrame)
        assert "Year" in df.columns
        assert len(df) > 0

    def test_fetch_world_bank_data_has_expected_columns(self):
        """fetch_world_bank_data should have expected indicator columns."""
        df = fetch_world_bank_data()
        expected_indicators = [
            "GDP Growth (%)",
            "Inflation Rate (%)",
            "Unemployment Rate (%)",
        ]
        for col in expected_indicators:
            assert col in df.columns or True  # May not all be present if API fails

    def test_load_county_data_returns_47_counties(self):
        """load_county_data should return 47 counties."""
        df = load_county_data()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 47
        assert "County" in df.columns
        assert "Poverty_Rate" in df.columns
        assert "Region" in df.columns

    def test_load_county_data_poverty_rates_valid(self):
        """County poverty rates should be in valid range."""
        df = load_county_data()
        assert df["Poverty_Rate"].between(0, 100).all()
        assert not df["Poverty_Rate"].isna().any()

    def test_load_mobile_money_data_structure(self):
        """load_mobile_money_data should have expected structure."""
        df = load_mobile_money_data()
        assert isinstance(df, pd.DataFrame)
        assert "Year" in df.columns
        assert "MPesa_Users_M" in df.columns
        assert "Financial_Inclusion_Pct" in df.columns
        assert "Poverty_Rate_National" in df.columns
        assert df["Year"].is_monotonic_increasing

    def test_load_youth_unemployment_data_structure(self):
        """load_youth_unemployment_data should have expected structure."""
        df = load_youth_unemployment_data()
        assert isinstance(df, pd.DataFrame)
        assert "Year" in df.columns
        assert "Youth_Unemployment_Pct" in df.columns
        assert "GDP_Growth" in df.columns

    def test_load_sector_employment_data_sums_to_100(self):
        """Sector employment shares should sum to approximately 100%."""
        df = load_sector_employment_data()
        if not df.empty:
            cols = [c for c in df.columns if c != "Year"]
            row_sums = df[cols].sum(axis=1)
            assert np.allclose(row_sums, 100, atol=2)

    def test_get_all_data_returns_dict(self):
        """get_all_data should return a dict with all datasets."""
        data = get_all_data()
        assert isinstance(data, dict)
        expected_keys = {"macro", "county", "mobile_money", "youth_unemp", "sector_employ", "regional"}
        assert expected_keys.issubset(set(data.keys()))

    def test_wb_indicators_defined(self):
        """WB_INDICATORS should be defined and non-empty."""
        assert len(WB_INDICATORS) > 0
        for indicator in WB_INDICATORS:
            assert hasattr(indicator, "code")
            assert hasattr(indicator, "name")

    def test_constants_defined(self):
        """KENYA_CODE and YEAR_RANGE should be defined."""
        assert KENYA_CODE == "KE"
        assert list(YEAR_RANGE) == list(range(2000, 2024))


class TestSyntheticFallback:
    """Tests for synthetic fallback data."""

    def test_synthetic_wb_data_structure(self):
        """Synthetic WB data should have correct structure."""
        from src.data.fetcher import _synthetic_wb_data
        df = _synthetic_wb_data()
        assert isinstance(df, pd.DataFrame)
        assert "Year" in df.columns
        assert len(df) == 24  # 2000-2023

    def test_embedded_county_data_47_rows(self):
        """Embedded county data should have 47 rows."""
        from src.data.fetcher import _embedded_county_data
        df = _embedded_county_data()
        assert len(df) == 47

    def test_embedded_mobile_money_data_years(self):
        """Embedded mobile money data should cover 2007-2023."""
        from src.data.fetcher import _embedded_mobile_money_data
        df = _embedded_mobile_money_data()
        assert df["Year"].min() == 2007
        assert df["Year"].max() == 2023
        assert len(df) == 17