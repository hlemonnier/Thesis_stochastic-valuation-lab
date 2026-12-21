"""One-year cash-flow scenarios using a workbook of monthly WRDS rates."""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cash_flow_valuation import (
    DEFAULT_JUMPS,
    JumpRisk,
    annual_rate,
    discount_rate,
    estimates,
    fiscal_history,
    one_year_paths,
)
from valuation_inputs import monthly_returns, retrieve_company_data, wrds_connection
from valuation_report import plot_sensitivity, report

excel_file = os.environ.get("MNA_MONTHLY_WORKBOOK", "m_and_a_data.xlsx")


def retrieve_and_save_data(sample_percentage=100):
    with wrds_connection() as conn:
        rows, links = retrieve_company_data(conn, sample_percentage)
        monthly = monthly_returns(conn)
    risk_free = annual_rate(monthly)
    rows["average_interest_rate"] = risk_free
    with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
        rows.to_excel(writer, sheet_name="Final Data", index=False)
        monthly.to_excel(writer, sheet_name="Interest Rate Data", index=False)
        links.to_excel(writer, sheet_name="Merged Data", index=False)

    eligible = _eligible_firms(rows).index
    # The original notebook call expects a percent rate and the sample keys.
    return rows[rows["gvkey"].isin(eligible)], 100 * risk_free, eligible.tolist()


def _eligible_firms(rows):
    history = fiscal_history(rows[["gvkey", "fyear", "fcf"]].dropna())
    groups = history.groupby("gvkey")["fcf"]
    firms = groups.agg(["mean", "size"])
    firms["spread"] = groups.std(ddof=0) * 1.2
    firms = firms[(firms["size"] >= 3) & (firms["mean"] > 1000)]
    if firms.empty:
        raise ValueError(
            "No companies with at least three years and mean FCF above 1000"
        )
    return firms


def _company_paths(company_data, trials, rate_percent, scale_factor, jumps):
    """Original notebook interface uses a percent rate and optional unit conversion."""
    row = company_data.iloc[0]
    values = np.asarray(row["fcf"], dtype=float) * scale_factor
    return one_year_paths(
        values.mean(),
        values.std() * 1.2,
        discount_rate(rate_percent / 100),
        trials=trials,
        jumps=jumps,
        seed=[42, int(row.get("gvkey", 0))],
    )


def monte_carlo_simulation(
    company_data, num_simulations, average_annualized_rate, scale_factor=1.0
):
    basic, _ = _company_paths(
        company_data,
        num_simulations,
        average_annualized_rate,
        scale_factor,
        JumpRisk(0),
    )
    return float(basic.mean())


def jump_diffusion_simulation(
    company_data,
    num_simulations,
    average_annualized_rate,
    jump_intensity,
    jump_mean,
    jump_std,
    scale_factor=1.0,
):
    jumps = JumpRisk(jump_intensity, jump_mean, jump_std)
    _, jumped = _company_paths(
        company_data, num_simulations, average_annualized_rate, scale_factor, jumps
    )
    return float(jumped.mean())


def annual_panel(
    rows, risk_free, *, trials=1_000_000, seed=42, jumps=DEFAULT_JUMPS, plots=False
):
    """Retain the original screen and 20% stress on historical cash-flow dispersion."""
    firms = _eligible_firms(rows)
    rate = discount_rate(risk_free)
    records = []
    for key, mean, _, spread in firms.itertuples(name=None):
        paths = one_year_paths(
            mean, spread, rate, trials=trials, seed=[seed, int(key)], jumps=jumps
        )
        records.append(estimates(mean / (1 + rate), *paths))
    if plots:
        sensitivity_analysis(firms.iloc[0], rate, trials, seed)
    return pd.DataFrame(records, index=firms.index)


def sensitivity_analysis(firm, rate, trials, seed):
    spreads = np.linspace(0.1, 0.5, 10)
    intensities = np.linspace(0, 0.5, 10)
    widths = []
    for spread in spreads:
        basic, _ = one_year_paths(
            firm["mean"],
            firm["mean"] * spread,
            rate,
            trials=trials,
            seed=seed,
            jumps=JumpRisk(0),
        )
        widths.append(np.ptp(np.percentile(basic, [5, 95])))
    plot_sensitivity(spreads, widths, "Cash-flow SD relative to mean")
    widths = []
    for intensity in intensities:
        _, jumped = one_year_paths(
            firm["mean"],
            firm["spread"],
            rate,
            trials=trials,
            seed=seed,
            jumps=JumpRisk(intensity),
        )
        widths.append(np.ptp(np.percentile(jumped, [5, 95])))
    plot_sensitivity(intensities, widths, "Expected jumps per year")
    plt.show()


def run_monthly(workbook, *, trials=1_000_000, seed=42, plots=False):
    with pd.ExcelFile(workbook) as book:
        if "Interest Rate Data" not in book.sheet_names:
            raise ValueError(
                "This model requires monthly rates in an Interest Rate Data sheet. "
                "Set MNA_MONTHLY_WORKBOOK to the monthly WRDS workbook."
            )
        rows = book.parse("Final Data")
        risk_free = annual_rate(book.parse("Interest Rate Data"))
    return annual_panel(rows, risk_free, trials=trials, seed=seed, plots=plots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if not Path(excel_file).exists():
        retrieve_and_save_data()
    results = run_monthly(
        excel_file, trials=args.trials, seed=args.seed, plots=not args.no_plots
    )
    report(results, plots=not args.no_plots)
    return results


if __name__ == "__main__":
    valuations = main()
    basic_valuations = valuations["basic"]
    jump_diffusion_valuations = valuations["jump"]
