"""One-year standalone cash-flow scenarios for Microsoft and Activision Blizzard."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cash_flow_valuation import (
    JumpRisk,
    annual_rate,
    discount_rate,
    fiscal_history,
    one_year_paths,
)
from valuation_inputs import monthly_returns, wrds_connection

MICROSOFT = 12141
ACTIVISION = 180405


def case_inputs(workbook=None):
    """Use matched fiscal years in both histories, preserving historical identifiers."""
    if workbook is not None:
        data = pd.read_excel(workbook, sheet_name="Final Data")
    else:
        with wrds_connection() as conn:
            data = conn.raw_sql("""
                SELECT gvkey, fyear, oancf, capx
                FROM comp.funda
                WHERE gvkey IN ('012141', '180405')
                    AND indfmt='INDL' AND datafmt='STD'
                    AND popsrc='D' AND consol='C'
                    AND fyear BETWEEN 2015 AND 2023
            """)
            data["fcf"] = data["oancf"] - data["capx"]
            data["average_interest_rate"] = annual_rate(monthly_returns(conn))

    data = data.dropna(subset=["gvkey", "fyear", "fcf", "average_interest_rate"]).copy()
    data["gvkey"] = pd.to_numeric(data["gvkey"])
    rows = data[
        data.gvkey.isin([MICROSOFT, ACTIVISION]) & data.fyear.between(2015, 2023)
    ]
    history = fiscal_history(rows)
    matched = history.pivot(index="fyear", columns="gvkey", values="fcf")
    matched = matched.reindex(columns=[MICROSOFT, ACTIVISION]).dropna()
    if matched.empty:
        raise ValueError("No overlapping fiscal years for Microsoft and Activision")
    rate = history[history.fyear.isin(matched.index)]["average_interest_rate"].mean()
    return matched, rate


def _company_paths(flows, rate, key, trials, seed):
    values = np.asarray(flows, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError(f"Missing or invalid cash-flow history for {key}")
    spread = values.std(ddof=1) * 1.2 if len(values) > 1 else 0
    paths, _ = one_year_paths(
        values.mean(), spread, rate, trials=trials, seed=[seed, key], jumps=JumpRisk(0)
    )
    return paths


def monte_carlo_simulation(company_data, num_simulations, average_annualized_rate):
    """Notebook draws with a fixed decimal rate and observed volatility per trial."""
    key = int(company_data["gvkey"].iloc[0])
    draws = _company_paths(company_data["fcf"], 0, key, num_simulations, 42)
    rates = np.full(num_simulations, average_annualized_rate / 100)
    volatility = np.full(num_simulations, company_data["volatility"].mean())
    return draws, rates, volatility


def combined_paths(microsoft, activision, risk_free, *, trials=10_000, seed=42):
    """Sum the two independent one-year PVs within each trial, without synergies."""
    rate = discount_rate(risk_free)
    return _company_paths(microsoft, rate, MICROSOFT, trials, seed) + _company_paths(
        activision, rate, ACTIVISION, trials, seed
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workbook", type=Path, help="Use the offline annual Treasury workbook"
    )
    parser.add_argument("--trials", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    matched, risk_free = case_inputs(args.workbook)
    paths = combined_paths(
        matched[MICROSOFT],
        matched[ACTIVISION],
        risk_free,
        trials=args.trials,
        seed=args.seed,
    )
    control = matched.sum(axis=1).mean() / (1 + discount_rate(risk_free))
    print(f"Matched fiscal years = {matched.index.tolist()}")
    print(f"Direct one-year PV in input units = {control:.6g}")
    print(f"Combined mean PV = {paths.mean():.6g}, path SD = {paths.std():.6g}")
    print(
        f"2.5th and 97.5th percentiles across trials = {np.percentile(paths, [2.5, 97.5])}"
    )
    if not args.no_plots:
        plt.hist(paths, bins=50, edgecolor="k", alpha=0.7)
        plt.title("Microsoft and Activision one-year cash-flow scenarios")
        plt.xlabel("Combined present value in input units")
        plt.ylabel("Trials")
        plt.show()
    return paths


if __name__ == "__main__":
    discounted_combined_fcf = main()
    combined_valuation = discounted_combined_fcf.mean()
