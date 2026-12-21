"""Reporting shared by the two cash-flow panels."""

import matplotlib.pyplot as plt
import numpy as np

from valuation_inputs import log_histogram_values, valuation_std


def report(results, *, plots=True):
    print(
        f"Companies valued = {len(results)}. Present values use the input cash-flow unit."
    )
    print("The direct DCF is the expected PV in both models.")
    exact = results["expected"]
    print(f"Mean direct DCF = {exact.mean():.6g}")
    print(f"Direct DCF range = {exact.min():.6g} to {exact.max():.6g}")
    print(
        "Use direct DCF for expected amounts and simulated percentiles for dispersion."
    )
    for key, label in (("basic", "Basic"), ("jump", "With jumps")):
        values = results[key]
        gaps = (values - exact).abs()
        deviations = gaps > 0.05 * exact.abs()
        print(label)
        print(
            f"Mean = {values.mean():.6g}, cross-company SD = {valuation_std(values):.6g}"
        )
        print(
            f"Cross-company 2.5th and 97.5th percentiles = {np.percentile(values, [2.5, 97.5])}"
        )
        print(f"Lowest = {values.min():.6g} (gvkey {values.idxmin()})")
        print(f"Highest = {values.max():.6g} (gvkey {values.idxmax()})")
        print(f"Monte Carlo estimates over 5% from direct DCF = {deviations.sum()}")
        outliers = results.index[gaps > 0.50 * exact.abs()]
        if len(outliers):
            keys = ", ".join(map(str, outliers[:10]))
            print(
                f"Over 50% away = {len(outliers)} companies. First affected keys = {keys}"
            )
    if not plots:
        return

    for logged in (False, True):
        _, ax = plt.subplots()
        for key, label in (
            ("expected", "Direct DCF"),
            ("basic", "Basic"),
            ("jump", "With jumps"),
        ):
            values = results[key]
            if logged:
                values = log_histogram_values(values)
            if len(values):
                ax.hist(values, bins=50, alpha=0.5, label=label)
        if not ax.has_data():
            plt.close(ax.figure)
            continue
        ax.set(
            title="Expected and simulated mean present values",
            ylabel="Companies",
            xlabel="log(1 + PV) for PV above −1" if logged else "PV in input units",
        )
        ax.legend()
    plt.show()


def plot_sensitivity(x, widths, label):
    _, ax = plt.subplots()
    ax.plot(x, widths)
    ax.set(xlabel=label, ylabel="90% path interval width in input units")
