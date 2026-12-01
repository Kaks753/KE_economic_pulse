"""
Data Validation Module — Pydantic models for runtime data validation.
Ensures data integrity across all datasets before rendering.
"""

from __future__ import annotations

import warnings
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

warnings.filterwarnings("ignore")


class MacroIndicators(BaseModel):
    """Single row of macro-economic indicators for Kenya."""

    year: int = Field(ge=1960, le=2030, alias="Year")
    gdp_growth: float | None = Field(default=None, ge=-20, le=20, alias="GDP Growth (%)")
    inflation_rate: float | None = Field(default=None, ge=-5, le=50, alias="Inflation Rate (%)")
    unemployment_rate: float | None = Field(default=None, ge=0, le=50, alias="Unemployment Rate (%)")
    gini_index: float | None = Field(default=None, ge=0, le=100, alias="Gini Index (Inequality)")
    poverty_headcount: float | None = Field(default=None, ge=0, le=100, alias="Poverty Headcount Ratio (%)")
    remittances_pct_gdp: float | None = Field(default=None, ge=0, le=20, alias="Remittances (% of GDP)")
    youth_unemployment: float | None = Field(default=None, ge=0, le=100, alias="Youth Unemployment (%)")
    mobile_subscriptions: float | None = Field(default=None, ge=0, le=200, alias="Mobile Subscriptions (per 100)")
    electricity_access: float | None = Field(default=None, ge=0, le=100, alias="Access to Electricity (%)")
    adult_literacy: float | None = Field(default=None, ge=0, le=100, alias="Adult Literacy Rate (%)")
    total_population: int | None = Field(default=None, ge=1_000_000, le=100_000_000, alias="Total Population")
    gdp_per_capita: float | None = Field(default=None, ge=100, le=10_000, alias="GDP per Capita (constant USD)")
    exports_pct_gdp: float | None = Field(default=None, ge=0, le=100, alias="Exports (% of GDP)")
    imports_pct_gdp: float | None = Field(default=None, ge=0, le=100, alias="Imports (% of GDP)")
    government_debt_pct_gdp: float | None = Field(default=None, ge=0, le=150, alias="Government Debt (% of GDP)")

    @field_validator("*", mode="before")
    @classmethod
    def convert_empty_strings_to_none(cls, v: Any) -> Any:
        if v == "" or v == "NA" or v == "N/A":
            return None
        return v

    @model_validator(mode="after")
    def check_consistency(self) -> MacroIndicators:
        if self.gdp_growth is not None and self.poverty_headcount is not None:
            if self.gdp_growth > 10 and self.poverty_headcount > 50:
                warnings.warn(f"Year {self.year}: High GDP growth ({self.gdp_growth}%) but high poverty ({self.poverty_headcount}%)")
        return self


class CountyData(BaseModel):
    """Single county record from KNBS 2019 Census."""

    county: str = Field(min_length=1, alias="County")
    poverty_rate: float = Field(ge=0, le=100, alias="Poverty_Rate")
    population_2019: int = Field(ge=10_000, le=5_000_000, alias="Population_2019")
    unemployment_rate: float = Field(ge=0, le=100, alias="Unemployment_Rate")
    mobile_penetration: float = Field(ge=0, le=100, alias="Mobile_Penetration")
    electricity_access: float = Field(ge=0, le=100, alias="Electricity_Access")
    hdi_score: float = Field(ge=0.1, le=1.0, alias="HDI_Score")
    latitude: float = Field(ge=-5, le=5, alias="Latitude")
    longitude: float = Field(ge=33, le=42, alias="Longitude")
    region: str = Field(min_length=1, alias="Region")

    @field_validator("county")
    @classmethod
    def normalize_county_name(cls, v: str) -> str:
        return v.strip().title()


class MobileMoneyData(BaseModel):
    """Annual mobile money / M-Pesa statistics."""

    year: int = Field(ge=2007, le=2030, alias="Year")
    mpesa_agents: int = Field(ge=0, alias="MPesa_Agents")
    mpesa_users_m: float = Field(ge=0, le=60, alias="MPesa_Users_M")
    mobile_money_volume_b_kes: float = Field(ge=0, alias="Mobile_Money_Volume_B_KES")
    financial_inclusion_pct: float = Field(ge=0, le=100, alias="Financial_Inclusion_Pct")
    poverty_rate_national: float = Field(ge=0, le=100, alias="Poverty_Rate_National")
    gdp_growth: float | None = Field(default=None, ge=-10, le=15, alias="GDP_Growth")
    remittances_b_usd: float = Field(ge=0, le=10, alias="Remittances_B_USD")


class YouthUnemploymentData(BaseModel):
    """Annual youth unemployment with structural factors."""

    year: int = Field(ge=2000, le=2030, alias="Year")
    youth_unemployment_pct: float = Field(ge=0, le=50, alias="Youth_Unemployment_Pct")
    gdp_growth: float = Field(ge=-10, le=15, alias="GDP_Growth")
    university_enrollment_k: float = Field(ge=0, alias="University_Enrollment_K")
    fdi_inflows_b_usd: float = Field(ge=0, le=5, alias="FDI_Inflows_B_USD")
    population_m: float = Field(ge=30, le=70, alias="Population_M")
    internet_users_pct: float = Field(ge=0, le=100, alias="Internet_Users_Pct")
    inflation_rate: float = Field(ge=-5, le=50, alias="Inflation_Rate")


class SectorEmploymentData(BaseModel):
    """Annual sector employment shares (must sum to ~100%)."""

    year: int = Field(ge=2000, le=2030, alias="Year")
    agriculture: float = Field(ge=0, le=100, alias="Agriculture")
    manufacturing: float = Field(ge=0, le=100, alias="Manufacturing")
    ict_services: float = Field(ge=0, le=100, alias="ICT_Services")
    finance_banking: float = Field(ge=0, le=100, alias="Finance_Banking")
    trade_retail: float = Field(ge=0, le=100, alias="Trade_Retail")
    tourism_hospitality: float = Field(ge=0, le=100, alias="Tourism_Hospitality")
    construction: float = Field(ge=0, le=100, alias="Construction")
    education_health: float = Field(ge=0, le=100, alias="Education_Health")
    other: float = Field(ge=-10, le=100, alias="Other")

    @model_validator(mode="after")
    def check_sum_approx_100(self) -> SectorEmploymentData:
        total = (
            self.agriculture + self.manufacturing + self.ict_services +
            self.finance_banking + self.trade_retail + self.tourism_hospitality +
            self.construction + self.education_health + self.other
        )
        if abs(total - 100) > 2.0:
            warnings.warn(f"Year {self.year}: Sector shares sum to {total:.1f}%, expected ~100%")
        return self


def validate_dataframe(
    df: pd.DataFrame,
    model_class: type[BaseModel],
    alias_mapping: dict[str, str] | None = None,
) -> tuple[list[BaseModel], list[dict[str, Any]]]:
    """
    Validate DataFrame rows against a Pydantic model.

    Returns:
        Tuple of (valid_models, validation_errors)
        validation_errors contains dicts with 'row_index', 'errors', 'data'
    """
    valid = []
    errors = []

    for idx, row in df.iterrows():
        data = row.to_dict()

        if alias_mapping:
            data = {alias_mapping.get(k, k): v for k, v in data.items()}

        try:
            model = model_class(**data)
            valid.append(model)
        except Exception as e:
            errors.append({
                "row_index": int(idx),
                "errors": str(e),
                "data": data,
            })

    return valid, errors


def validate_all_datasets(data: dict[str, pd.DataFrame]) -> dict[str, dict[str, Any]]:
    """
    Run validation on all loaded datasets.

    Returns summary dict with counts and any errors.
    """
    results = {}

    validators = {
        "macro": (MacroIndicators, None),
        "county": (CountyData, None),
        "mobile_money": (MobileMoneyData, None),
        "youth_unemp": (YouthUnemploymentData, None),
        "sector_employ": (SectorEmploymentData, None),
    }

    for key, (model_class, alias_map) in validators.items():
        if key not in data:
            results[key] = {"status": "missing", "valid": 0, "errors": 0}
            continue

        df = data[key]
        valid, errors = validate_dataframe(df, model_class, alias_map)

        results[key] = {
            "status": "ok" if not errors else "errors",
            "total_rows": len(df),
            "valid": len(valid),
            "errors": len(errors),
            "error_details": errors[:5],  # First 5 errors
        }

    return results


def get_data_quality_report(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Generate a data quality report as a DataFrame."""
    validation = validate_all_datasets(data)

    rows = []
    for dataset, result in validation.items():
        rows.append({
            "Dataset": dataset,
            "Status": result["status"],
            "Total Rows": result.get("total_rows", 0),
            "Valid Rows": result.get("valid", 0),
            "Error Rows": result.get("errors", 0),
            "Error Rate": f"{result.get('errors', 0) / max(result.get('total_rows', 1), 1) * 100:.1f}%",
        })

    return pd.DataFrame(rows)