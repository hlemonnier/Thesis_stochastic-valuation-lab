"""Financial inputs and mapping from finite simulation results back to companies."""

import numpy as np
import pandas as pd


def annual_volatility(returns):
    """Annualize daily population standard deviations without grouping columns."""
    daily = returns.groupby(["permno", "year"])["ret"].std(ddof=0)
    return (daily * np.sqrt(252)).rename("volatility").reset_index()


def company_rows(data):
    """Deal attributes are optional. Only the inputs of the simulation are required."""
    metrics = ["fcf", "volatility", "average_interest_rate"]
    usable = data["gvkey"].notna() & np.isfinite(data[metrics]).fillna(False).all(
        axis=1
    )
    result = data.loc[usable & data["volatility"].ge(0)].copy()
    if result.empty:
        raise ValueError(
            "No usable company rows with cash flow, volatility and interest rate"
        )
    return result


def finite_valuations(keys, estimates, model):
    """Keep the original company key when a simulation has no finite estimate."""
    values = pd.Series(estimates, index=list(keys), dtype=float)
    finite = values[np.isfinite(values)]
    if finite.empty:
        raise ValueError(f"No finite valuations for {model}. Check the input data.")
    if len(finite) != len(values):
        print(
            f"{model} excluded {len(values) - len(finite)} nonfinite estimates out of {len(values)} companies."
        )
    return finite


def log_histogram_values(values):
    """Restrict the log view, while the linear view and summaries keep negative values."""
    values = np.asarray(values)
    return np.log1p(values[values > -1])


def sample_volatility(mean, sigma, size):
    """Zero observed volatility is the degenerate limit of the lognormal draw."""
    # Still draw for a flat series to preserve the random stream for later companies.
    location = -np.inf if mean == 0 else np.log(mean)
    return np.random.lognormal(location, sigma, size)


def valuation_std(values):
    """Scale before squaring when large, finite valuations would overflow."""
    values = np.asarray(values, dtype=float)
    scale = np.max(np.abs(values))
    if scale == 0:
        return 0.0
    return scale * np.std(values / scale)
