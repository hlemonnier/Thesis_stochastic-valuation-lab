"""Annual, finite-horizon cash-flow scenarios from the Treasury workbook."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cash_flow_valuation import (
    JumpRisk,
    company_inputs,
    discount_rate,
    pv_paths,
    value_panel,
)
from valuation_inputs import company_rows, retrieve_company_data, wrds_connection
from valuation_report import plot_sensitivity, report

excel_file = "m_and_a_data.xlsx"


def retrieve_and_save_data(sample_percentage=100):
    with wrds_connection() as conn:
        rows, links = retrieve_company_data(conn, sample_percentage)
    path = Path("1-Year Treasury Bill Rate.xls")
    rates = pd.read_excel(path if path.exists() else "treasury_1y_bill_rate.xls")
    rates["year"] = pd.to_datetime(rates["date"]).dt.year
    rates["rate"] = rates["rate"].astype(str).str.replace(",", ".").astype(float) / 100
    yearly = rates.groupby("year")["rate"].mean().rename("average_interest_rate")
    rows = company_rows(rows.join(yearly, on="fyear"))
    with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
        rows.to_excel(writer, sheet_name="Final Data", index=False)
        rates.to_excel(writer, sheet_name="Treasury Rates", index=False)
        links.to_excel(writer, sheet_name="Merged Data", index=False)
    return rows


def _company_paths(company_data, trials, jumps):
    """Notebook input is one row with a chronological list of annual cash flows."""
    row = company_data.iloc[0]
    return pv_paths(
        row["fcf"][-1],
        row["volatility"],
        discount_rate(row["average_interest_rate"]),
        trials=trials,
        jumps=jumps,
        seed=[42, int(row.get("gvkey", 0))],
    )


def monte_carlo_simulation(company_data, num_simulations):
    basic, _ = _company_paths(company_data, num_simulations, JumpRisk(0))
    return float(basic.mean())


def jump_diffusion_simulation(
    company_data, num_simulations, jump_intensity, jump_mean, jump_std
):
    jumps = JumpRisk(jump_intensity, jump_mean, jump_std)
    _, jumped = _company_paths(company_data, num_simulations, jumps)
    return float(jumped.mean())


def sensitivity_analysis(rows, years, growth, trials, seed):
    """Report dispersion. Expected PV is invariant to compensated shock risk."""
    firm = company_inputs(rows).iloc[0]
    rate = discount_rate(firm.average_interest_rate)
    settings = {"years": years, "growth": growth, "trials": trials, "seed": seed}
    vols = np.linspace(0.1, 0.5, 10)
    intensities = np.linspace(0, 0.5, 10)
    widths = []
    for vol in vols:
        basic, _ = pv_paths(firm.fcf, vol, rate, **settings)
        widths.append(np.ptp(np.percentile(basic, [5, 95])))
    plot_sensitivity(vols, widths, "Annual volatility proxy")
    widths = []
    for intensity in intensities:
        _, jump = pv_paths(
            firm.fcf, firm.volatility, rate, jumps=JumpRisk(intensity), **settings
        )
        widths.append(np.ptp(np.percentile(jump, [5, 95])))
    plot_sensitivity(intensities, widths, "Expected jumps per year")
    plt.show()


def run_valuation(
    workbook=excel_file, *, years=5, growth=0.0, trials=10_000, seed=42, plots=False
):
    """Load the historical panel, retaining one keyed estimate per company."""
    rows = pd.read_excel(workbook, sheet_name="Final Data")
    usable = company_rows(rows)
    print(f"Usable input rows = {len(usable)} of {len(rows)}")
    results = value_panel(usable, years=years, growth=growth, trials=trials, seed=seed)
    if plots:
        sensitivity_analysis(usable, years, growth, trials, seed)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument(
        "--growth", type=float, default=0.0, help="Annual expected growth as a decimal"
    )
    parser.add_argument("--trials", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="Write a new CSV with per-company results"
    )
    args = parser.parse_args()
    if not Path(excel_file).exists():
        retrieve_and_save_data()
    print(
        f"Forecast years = {args.years}, growth = {args.growth:.2%}, trials = {args.trials}, seed = {args.seed}"
    )
    results = run_valuation(
        years=args.years,
        growth=args.growth,
        trials=args.trials,
        seed=args.seed,
        plots=not args.no_plots,
    )
    if args.output:
        results.to_csv(args.output, mode="x")
    report(results, plots=not args.no_plots)
    return results


if __name__ == "__main__":
    valuations = main()
    basic_valuations = valuations["basic"]
    jump_diffusion_valuations = valuations["jump"]
