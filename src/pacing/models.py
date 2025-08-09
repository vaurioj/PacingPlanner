from typing import List, Optional, Literal, Dict
from datetime import date
from pydantic import BaseModel, Field, field_validator


class Strategy(BaseModel):
    name: str = Field(description="Strategy name, e.g., Partners Fund")
    target_weight: float = Field(ge=0.0, description="Target weight as a fraction (0-1)")


class PacingAssumptions(BaseModel):
    call_curve: List[float] = Field(description="Annual call fractions that sum to ~1.0")
    distribution_curve: List[float] = Field(
        description="Annual distribution fractions (start after ramp) that sum to ~1.0"
    )
    pm_nav_return: float = Field(0.08, description="Annual NAV return for PM cohorts")
    plan_return: float = Field(0.05, description="Annual plan asset return")
    mayfair_holding_period_years: int = Field(5, ge=1, description="Holding period in years for Mayfair cohorts (single-asset)")

    @field_validator("call_curve", "distribution_curve")
    @classmethod
    def validate_non_negative_and_reasonable(cls, v: List[float]) -> List[float]:
        if any(x < 0 for x in v):
            raise ValueError("Curves must be non-negative")
        if len(v) < 1:
            raise ValueError("Curves must have at least 1 element")
        return v


class Constraints(BaseModel):
    min_annual_commitment: float = Field(0.0, ge=0.0)
    max_annual_commitment: Optional[float] = Field(default=None, ge=0.0)
    yoy_change_cap: Optional[float] = Field(
        default=0.25,
        ge=0.0,
        description="Max year-over-year change as a fraction (e.g., 0.25 for 25%)",
    )


class OfferingSchedule(BaseModel):
    current_year: int = Field(2025, description="Calendar year for the first simulation year")
    co_invest_frequency_years: int = Field(2, ge=1, description="Co-Investment fund frequency in years")
    co_invest_next_year: int = Field(2026, description="Next offering calendar year for Co-Investment fund")
    reallocate_if_unavailable: bool = Field(
        True,
        description="If a strategy is unavailable in a year, reallocate its weight to available strategies",
    )


# ----------------------
# Pods and funds
# ----------------------
class PodTargets(BaseModel):
    growth: float = Field(ge=0.0, le=1.0, description="Equity portfolio target as a fraction (0-1)")
    safety: float = Field(ge=0.0, le=1.0, description="Bond portfolio target as a fraction (0-1)")
    diversifiers: float = Field(ge=0.0, le=1.0, description="Hedge fund portfolio target as a fraction (0-1)")
    aspirational: float = Field(ge=0.0, le=1.0, description="Private assets allocation target as a fraction (0-1)")

    @field_validator("growth", "safety", "diversifiers", "aspirational")
    @classmethod
    def validate_fraction(cls, v: float) -> float:
        if v < 0 or v > 1:
            raise ValueError("Pod targets must be within [0, 1]")
        return v


Vehicle = Literal["Partners Fund", "Co-Investment Fund", "Mayfair"]


class FundAssumptions(BaseModel):
    call_curve: List[float] = Field(description="Annual call fractions (sum ~1.0)")
    distribution_curve: List[float] = Field(description="Annual distribution fractions (sum ~1.0)")
    use_takahashi: bool = Field(False, description="If True, interpret/derive curves via a Takahashi-style J-curve model")
    takahashi_peak_year: Optional[int] = Field(default=3, ge=1)
    takahashi_depth: Optional[float] = Field(default=0.2, ge=0.0, le=1.0, description="Depth/shape parameter (0-1)")

    @field_validator("call_curve", "distribution_curve")
    @classmethod
    def validate_non_negative_and_reasonable(cls, v: List[float]) -> List[float]:
        if any(x < 0 for x in v):
            raise ValueError("Curves must be non-negative")
        if len(v) < 1:
            raise ValueError("Curves must have at least 1 element")
        return v


class ExistingFund(BaseModel):
    name: str
    vehicle: Vehicle
    total_commitment: float = Field(ge=0.0, description="Total commitment in USD")
    total_called_capital: float = Field(ge=0.0, description="Total capital called to date in USD")
    uncalled_capital: float = Field(ge=0.0, description="Remaining uncalled capital in USD")
    total_distributions: float = Field(ge=0.0, description="Total distributions to date in USD")
    inception_date: date
    nav: float = Field(ge=0.0, description="Most recent NAV in USD")
    assumptions: Optional[FundAssumptions] = None


class FutureFund(BaseModel):
    name: str
    vehicle: Vehicle
    planned_commitment: float = Field(ge=0.0, description="Planned commitment in USD")
    assumptions: FundAssumptions

    @field_validator("planned_commitment")
    @classmethod
    def validate_commitment(cls, v: float, info):
        vehicle_value = None
        try:
            vehicle_value = info.data.get("vehicle")  # type: ignore[attr-defined]
        except Exception:
            pass
        if vehicle_value == "Mayfair":
            if v < 250_000:
                raise ValueError("Mayfair minimum commitment is $250,000")
            if (v % 250_000) != 0:
                raise ValueError("Mayfair commitments must be in $250,000 increments")
        elif vehicle_value in ("Partners Fund", "Co-Investment Fund"):
            if v < 150_000:
                raise ValueError("Minimum commitment is $150,000 for this vehicle")
        return v


# ----------------------
# Capital Market Assumptions
# ----------------------
class AssetClassCMA(BaseModel):
    name: str
    expected_return: float = Field(description="Expected arithmetic return as a fraction (e.g., 0.06 for 6%)")
    expected_stdev: float = Field(ge=0.0, description="Expected standard deviation as a fraction (e.g., 0.15 for 15%)")


class CapitalMarketAssumptions(BaseModel):
    asset_classes: List[AssetClassCMA]
    # Correlation matrix sized N x N in row-major order
    correlation: List[List[float]] = Field(description="NxN correlation matrix with diagonals = 1")

    @field_validator("correlation")
    @classmethod
    def validate_corr(cls, corr: List[List[float]], info) -> List[List[float]]:
        n = len(info.data.get("asset_classes", [])) if hasattr(info, "data") else len(corr)
        if len(corr) != n:
            raise ValueError("Correlation matrix size must match number of asset classes")
        for i, row in enumerate(corr):
            if len(row) != n:
                raise ValueError("Correlation matrix must be square NxN")
            for j, v in enumerate(row):
                if i == j and abs(v - 1.0) > 1e-6:
                    raise ValueError("Correlation diagonal entries must be 1.0")
                if v < -1.0 or v > 1.0:
                    raise ValueError("Correlation values must be within [-1, 1]")
        return corr


class PodAssetMix(BaseModel):
    # Mapping of asset class name to weight fraction for each pod (weights per pod should sum to ~1)
    growth: Optional[Dict[str, float]] = None
    safety: Optional[Dict[str, float]] = None
    diversifiers: Optional[Dict[str, float]] = None
    aspirational: Optional[Dict[str, float]] = None


# ----------------------
# Portfolio inputs
# ----------------------
class PortfolioInputs(BaseModel):
    # Existing fields (kept for compatibility with earlier UI)
    current_plan_assets: float = Field(ge=0.0)
    current_pm_nav: float = Field(ge=0.0)
    target_pm_allocation: float = Field(ge=0.0, le=1.0)
    horizon_years: int = Field(ge=1)
    strategies: List[Strategy]
    assumptions: PacingAssumptions
    constraints: Constraints
    offering_schedule: OfferingSchedule

    # New fields
    total_portfolio_value: Optional[float] = Field(default=None, ge=0.0, description="Total portfolio value in USD")
    pod_targets: Optional[PodTargets] = None
    existing_funds: Optional[List[ExistingFund]] = None
    future_funds: Optional[List[FutureFund]] = None

    # New: capital market assumptions and pod asset mix
    cma: Optional[CapitalMarketAssumptions] = None
    pod_asset_mix: Optional[PodAssetMix] = None

    @field_validator("strategies")
    @classmethod
    def validate_strategies(cls, v: List[Strategy]) -> List[Strategy]:
        if len(v) != 3:
            raise ValueError("Exactly three strategies are required for this version")
        total_weight = sum(s.target_weight for s in v)
        if total_weight <= 0:
            raise ValueError("Strategy weights must sum to a positive value")
        return v
