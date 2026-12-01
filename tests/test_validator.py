"""
Tests for data validator module.
"""

import pytest
import pandas as pd
import numpy as np

from src.data.validator import (
    validate_dataframe,
    validate_all_datasets,
    get_data_quality_report,
    MacroIndicators,
    CountyData,
    MobileMoneyData,
    YouthUnemploymentData,
    SectorEmploymentData,
)


class TestPydanticModels:
    """Tests for Pydantic validation models."""

    def test_macro_indicators_valid(self):
        """Valid macro indicators should pass validation."""
        data = {
            "Year": 2020,
            "GDP Growth (%)": 5.2,
            "Inflation Rate (%)": 7.8,
            "Unemployment Rate (%)": 10.5,
            "Poverty Headcount Ratio (%)": 33.5,
        }
        model = MacroIndicators(**data)
        assert model.year == 2020
        assert model.gdp_growth == 5.2

    def test_macro_indicators_rejects_invalid_gdp(self):
        """Invalid GDP growth should be rejected."""
        data = {"Year": 2020, "GDP Growth (%)": 50.0}  # Too high
        with pytest.raises(Exception):
            MacroIndicators(**data)

    def test_macro_indicators_rejects_invalid_year(self):
        """Invalid year should be rejected."""
        data = {"Year": 1800}  # Too early
        with pytest.raises(Exception):
            MacroIndicators(**data)

    def test_county_data_valid(self):
        """Valid county data should pass validation."""
        data = {
            "County": "Nairobi",
            "Poverty_Rate": 17.0,
            "Population_2019": 4397073,
            "Unemployment_Rate": 26.5,
            "Mobile_Penetration": 98.2,
            "Electricity_Access": 92.4,
            "HDI_Score": 0.612,
            "Latitude": -1.2921,
            "Longitude": 36.8219,
            "Region": "Nairobi",
        }
        model = CountyData(**data)
        assert model.county == "Nairobi"
        assert model.poverty_rate == 17.0

    def test_county_data_normalizes_name(self):
        """County name should be normalized."""
        data = {
            "County": "  nairobi  ",
            "Poverty_Rate": 17.0,
            "Population_2019": 4397073,
            "Unemployment_Rate": 26.5,
            "Mobile_Penetration": 98.2,
            "Electricity_Access": 92.4,
            "HDI_Score": 0.612,
            "Latitude": -1.2921,
            "Longitude": 36.8219,
            "Region": "Nairobi",
        }
        model = CountyData(**data)
        assert model.county == "Nairobi"

    def test_mobile_money_data_valid(self):
        """Valid mobile money data should pass validation."""
        data = {
            "Year": 2020,
            "MPesa_Agents": 150000,
            "MPesa_Users_M": 30.0,
            "Mobile_Money_Volume_B_KES": 5000,
            "Financial_Inclusion_Pct": 80.0,
            "Poverty_Rate_National": 35.0,
            "Remittances_B_USD": 3.5,
        }
        model = MobileMoneyData(**data)
        assert model.year == 2020
        assert model.mpesa_users_m == 30.0

    def test_sector_employment_sums_to_100(self):
        """Sector employment should warn if not summing to ~100."""
        data = {
            "Year": 2020,
            "Agriculture": 40.0,
            "Manufacturing": 10.0,
            "ICT_Services": 5.0,
            "Finance_Banking": 5.0,
            "Trade_Retail": 15.0,
            "Tourism_Hospitality": 5.0,
            "Construction": 5.0,
            "Education_Health": 10.0,
            "Other": 5.0,  # Sum = 100
        }
        model = SectorEmploymentData(**data)
        assert model.year == 2020


class TestValidateDataFrame:
    """Tests for validate_dataframe function."""

    def test_validate_dataframe_all_valid(self):
        """All valid rows should pass."""
        df = pd.DataFrame([
            {"Year": 2020, "GDP Growth (%)": 5.0, "Inflation Rate (%)": 7.0},
            {"Year": 2021, "GDP Growth (%)": 4.5, "Inflation Rate (%)": 6.5},
        ])
        valid, errors = validate_dataframe(df, MacroIndicators)
        assert len(valid) == 2
        assert len(errors) == 0

    def test_validate_dataframe_with_errors(self):
        """Invalid rows should be captured in errors."""
        df = pd.DataFrame([
            {"Year": 2020, "GDP Growth (%)": 5.0},
            {"Year": 2021, "GDP Growth (%)": 100.0},  # Invalid
        ])
        valid, errors = validate_dataframe(df, MacroIndicators)
        assert len(valid) == 1
        assert len(errors) == 1
        assert errors[0]["row_index"] == 1


class TestValidateAllDatasets:
    """Tests for validate_all_datasets function."""

    def test_validate_all_datasets_structure(self, sample_macro_data, sample_county_data, sample_mobile_money_data):
        """validate_all_datasets should return expected structure."""
        data = {
            "macro": sample_macro_data,
            "county": sample_county_data,
            "mobile_money": sample_mobile_money_data,
        }
        result = validate_all_datasets(data)
        assert "macro" in result
        assert "county" in result
        assert "mobile_money" in result
        for key in result:
            assert "status" in result[key]
            assert "total_rows" in result[key]
            assert "valid" in result[key]
            assert "errors" in result[key]

    def test_validate_all_datasets_missing_key(self):
        """Missing dataset key should be marked as missing."""
        data = {"macro": pd.DataFrame({"Year": [2020], "GDP Growth (%)": [5.0]})}
        result = validate_all_datasets(data)
        assert result["county"]["status"] == "missing"
        assert result["mobile_money"]["status"] == "missing"


class TestGetDataQualityReport:
    """Tests for get_data_quality_report function."""

    def test_get_data_quality_report_returns_dataframe(self, sample_macro_data, sample_county_data):
        """Should return a DataFrame with quality metrics."""
        data = {"macro": sample_macro_data, "county": sample_county_data}
        report = get_data_quality_report(data)
        assert isinstance(report, pd.DataFrame)
        assert "Dataset" in report.columns
        assert "Status" in report.columns
        assert "Error Rate" in report.columns
        assert len(report) == 2