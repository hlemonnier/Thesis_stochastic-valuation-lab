"""Finite-horizon cash-flow scenarios. Rates are annual decimals and PV keeps FCF units."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from valuation_inputs import company_rows


def _check_finite(*values):
    if not np.isfinite(values).all():
        raise ValueError("Cash flows and model parameters must be finite")


def _positive_count(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")


def discount_rate(risk_free):
    """The paper's simplified 60/40 discount assumption with unit equity beta."""
    _check_finite(risk_free)
    if risk_free <= -1:
        raise ValueError("Annual risk-free rate must exceed -100%")
    return risk_free + 0.60 * 0.05


def annual_rate(monthly):
    """Mean of the per-calendar-year compounded WRDS monthly decimal returns."""
    dates = pd.to_datetime(monthly["date"]).dt.to_period("M")
    rates = monthly["rate"].astype(float)
    if monthly.empty or dates.isna().any() or dates.duplicated().any():
        raise ValueError("Expected one risk-free return per calendar month")
    if not np.isfinite(rates).all() or (rates <= -1).any():
        raise ValueError("Monthly risk-free returns must be finite and exceed -100%")
    years = (1 + rates).groupby(dates.dt.year)
    if not years.size().eq(12).all():
        raise ValueError("Each year needs twelve monthly risk-free returns")
    compounded = years.prod() - 1
    _check_finite(*compounded)
    return float(compounded.mean())


@dataclass(frozen=True)
class JumpRisk:
    """Annual Poisson intensity and the mean and SD of a single log jump."""

    intensity: float = 0.10
    mean: float = 0.05
    std: float = 0.10

    def __post_init__(self):
        _check_finite(self.intensity, self.mean, self.std)
        if self.intensity < 0 or self.std < 0:
            raise ValueError(
                "Jump intensity and standard deviation must be nonnegative"
            )

    def multiplier(self, rng, size):
        if self.intensity == 0:
            return 1.0
        count = rng.poisson(self.intensity, size)
        # Conditional on N, the sum of N independent normal log jumps is normal.
        increments = count * self.mean + np.sqrt(
            count
        ) * self.std * rng.standard_normal(size)
        # E[exp(sum of jumps)] = exp(lambda * (E[exp(single jump)] - 1)).
        compensation = self.intensity * np.expm1(self.mean + self.std**2 / 2)
        return np.exp(increments - compensation)


DEFAULT_JUMPS = JumpRisk()


def _annual_factor(rate, growth):
    _check_finite(rate, growth)
    if min(rate, growth) <= -1:
        raise ValueError("Discount and growth rates must exceed -100%")
    return (1 + growth) / (1 + rate)


def expected_pv(fcf, rate, *, years=5, growth=0.0):
    """Direct sum of expected discounted flows, also valid when growth equals rate."""
    _positive_count(years, "years")
    _check_finite(fcf)
    factor = _annual_factor(rate, growth)
    with np.errstate(over="raise", invalid="raise"):
        result = fcf * np.power(factor, np.arange(1, years + 1)).sum()
    _check_finite(result)
    return float(result)


def _streams(seed):
    diffusion, jumps = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(diffusion), np.random.default_rng(jumps)


def pv_paths(
    fcf,
    volatility,
    rate,
    *,
    years=5,
    growth=0.0,
    trials=10_000,
    seed=42,
    jumps=DEFAULT_JUMPS,
):
    """Return one PV per trial for a diffusion and its matched jump scenario.

    FCF at t=0 is observed. Each step advances the discounted FCF one year.
    The volatility proxy is the coefficient of variation of a one-year
    multiplier. Its log variance is log(1 + CV²).
    """
    _positive_count(years, "years")
    _positive_count(trials, "trials")
    _check_finite(fcf, volatility)
    if volatility < 0:
        raise ValueError("Volatility must be nonnegative")
    factor = _annual_factor(rate, growth)
    normal, jump_rng = _streams(seed)
    basic = np.zeros(trials)
    jumped = np.zeros(trials)
    current = np.full(trials, fcf, dtype=float)
    current_jump = current.copy()
    with np.errstate(over="raise", invalid="raise"):
        variance = np.log1p(volatility**2)
        sigma = np.sqrt(variance)
        for _ in range(years):
            multiplier = factor * np.exp(
                sigma * normal.standard_normal(trials) - variance / 2
            )
            current *= multiplier
            current_jump *= multiplier * jumps.multiplier(jump_rng, trials)
            basic += current
            jumped += current_jump
    return basic, jumped


def one_year_paths(mean, spread, rate, *, trials=10_000, seed=42, jumps=DEFAULT_JUMPS):
    """A signed normal cash-flow scenario with an optional proportional jump."""
    _check_finite(mean, spread)
    _positive_count(trials, "trials")
    if spread < 0:
        raise ValueError("Cash-flow spread must be nonnegative")
    normal, jump_rng = _streams(seed)
    with np.errstate(over="raise", invalid="raise"):
        basic = normal.normal(mean, spread, size=trials) * _annual_factor(rate, 0)
        return basic, basic * jumps.multiplier(jump_rng, trials)


def fiscal_history(rows):
    """Keep each fiscal year once, even when a company has several listings."""
    if rows.empty or rows[["gvkey", "fyear", "fcf"]].isna().any().any():
        raise ValueError("Need company, fiscal year and cash flow for each observation")
    if not np.isfinite(rows["fcf"]).all():
        raise ValueError("Nonfinite cash flow")
    by_year = rows.groupby(["gvkey", "fyear"], sort=True)
    if by_year["fcf"].nunique().gt(1).any():
        raise ValueError("Found conflicting cash flows for a company and fiscal year")
    metrics = {k: "mean" for k in ("volatility", "average_interest_rate") if k in rows}
    return by_year.agg({"fcf": "first", **metrics}).reset_index()


def company_inputs(rows):
    history = fiscal_history(company_rows(rows))
    return history.groupby("gvkey").agg(
        fcf=("fcf", "last"),
        volatility=("volatility", "mean"),
        average_interest_rate=("average_interest_rate", "mean"),
    )


def estimates(expected, basic, jump):
    """Use arithmetic means across trials and retain the path distributions' tails."""
    result = {"expected": expected}
    for model, paths in (("basic", basic), ("jump", jump)):
        result[model] = float(paths.mean())
        result[f"{model}_p05"], result[f"{model}_p95"] = np.percentile(paths, [5, 95])
    _check_finite(*result.values())
    return result


def value_panel(
    rows, *, years=5, growth=0.0, trials=10_000, seed=42, jumps=DEFAULT_JUMPS
):
    firms = company_inputs(rows)
    records = []
    for key, fcf, vol, risk_free in firms.itertuples(name=None):
        rate = discount_rate(risk_free)
        control = expected_pv(fcf, rate, years=years, growth=growth)
        paths = pv_paths(
            fcf,
            vol,
            rate,
            years=years,
            growth=growth,
            trials=trials,
            seed=[seed, int(key)],
            jumps=jumps,
        )
        records.append(estimates(control, *paths))
    return pd.DataFrame(records, index=firms.index)
