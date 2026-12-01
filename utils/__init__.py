"""
Utils Package — Shared utilities for Kenya Economic Pulse.
"""

from .chart_config import (
    PLOTLY_CONFIG,
    dark_layout,
    light_layout,
    get_layout,
    responsive_columns,
    kpi_card,
    get_categorical_colors,
    get_sequential_colors,
    get_status_color,
)

from src.data.fetcher import (
    get_all_data,
    fetch_world_bank_data,
    load_county_data,
    load_mobile_money_data,
    load_youth_unemployment_data,
    load_sector_employment_data,
    load_regional_stats,
    refresh_all_caches,
    DataFetchError,
)

from .ml_models import (
    cluster_counties,
    forecast_indicator,
    arima_forecast,
    mobile_money_poverty_model,
    youth_unemployment_model,
    simulate_scenario,
    compute_regional_stats,
    CLUSTER_NAMES,
    backtest_poverty_model,
    backtest_gdp_forecaster,
    register_trained_models,
)

from .report_generator import (
    generate_executive_summary,
    generate_html_summary,
    REPORTLAB_OK,
)

from src.data.validator import (
    validate_all_datasets,
    get_data_quality_report,
    MacroIndicators,
    CountyData,
    MobileMoneyData,
    YouthUnemploymentData,
    SectorEmploymentData,
)

__all__ = [
    # Chart config
    "PLOTLY_CONFIG",
    "dark_layout",
    "light_layout",
    "get_layout",
    "responsive_columns",
    "kpi_card",
    "get_categorical_colors",
    "get_sequential_colors",
    "get_status_color",
    # Data fetcher
    "get_all_data",
    "fetch_world_bank_data",
    "load_county_data",
    "load_mobile_money_data",
    "load_youth_unemployment_data",
    "load_sector_employment_data",
    "load_regional_stats",
    "refresh_all_caches",
    "DataFetchError",
    # ML models
    "cluster_counties",
    "forecast_indicator",
    "arima_forecast",
    "mobile_money_poverty_model",
    "youth_unemployment_model",
    "simulate_scenario",
    "compute_regional_stats",
    "CLUSTER_NAMES",
    "backtest_poverty_model",
    "backtest_gdp_forecaster",
    "register_trained_models",
    # Report generator
    "generate_executive_summary",
    "generate_html_summary",
    "REPORTLAB_OK",
    # Validator
    "validate_all_datasets",
    "get_data_quality_report",
    "MacroIndicators",
    "CountyData",
    "MobileMoneyData",
    "YouthUnemploymentData",
    "SectorEmploymentData",
]