"""Regression cases for incomplete workbooks and numerical boundaries.

Deal metadata can be absent, and a missing result in the middle must not
shift the company IDs. Invalid log inputs belong in the raw results only.
Flat returns have zero volatility and an all-missing group has no estimate.
"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from valuation_inputs import (
    annual_volatility,
    company_rows,
    finite_valuations,
    log_histogram_values,
    sample_volatility,
    valuation_std,
)


class ValuationInputsTest(unittest.TestCase):
    def test_require_financial_inputs_only(self):
        rows = pd.DataFrame(
            {
                "gvkey": [1, 2, 3, 4],
                "fcf": [1.0, np.nan, 3.0, 4.0],
                "volatility": [0.0, 0.1, 0.2, 0.1],
                "average_interest_rate": [0.03, 0.03, np.nan, np.inf],
                "dateann": [np.nan] * 4,
            }
        )
        self.assertEqual(company_rows(rows).gvkey.tolist(), [1])
        self.assertEqual(len(rows), 4)
        with self.assertRaisesRegex(ValueError, "No usable"):
            company_rows(rows.iloc[1:])

    def test_missing_and_nonfinite_results_keep_company_keys(self):
        values = finite_valuations(
            [10, 11, 12, 13], [np.nan, -2.0, np.inf, 9.0], "Basic"
        )
        self.assertEqual(values.idxmin(), 11)
        self.assertEqual(values.idxmax(), 13)
        with self.assertRaisesRegex(ValueError, "No finite"):
            finite_valuations([10], [np.nan], "Basic")

    def test_log_plot_does_not_change_raw_statistics(self):
        values = pd.Series([-3.0, -1.0, -0.5, 0.0, 1.0])
        plotted = log_histogram_values(values)
        np.testing.assert_array_equal(plotted, np.log1p([-0.5, 0.0, 1.0]))
        self.assertEqual(values.tolist(), [-3.0, -1.0, -0.5, 0.0, 1.0])
        self.assertEqual(len(log_histogram_values(values.iloc[:2])), 0)

    def test_volatility_uses_population_returns_and_preserves_groups(self):
        rows = pd.DataFrame(
            {
                "permno": [1, 1, 1, 2, 2, 3],
                "year": [2022] * 6,
                "ret": [0.02, np.nan, -0.02, 0.01, 0.01, np.nan],
            }
        )
        result = annual_volatility(rows)
        self.assertEqual(result.columns.tolist(), ["permno", "year", "volatility"])
        np.testing.assert_allclose(
            result.volatility, [0.02 * np.sqrt(252), 0.0, np.nan]
        )

    def test_zero_volatility_and_usual_lognormal_arguments(self):
        np.testing.assert_array_equal(sample_volatility(0.0, 0.03, 4), np.zeros(4))
        with patch("numpy.random.lognormal") as draw:
            sample_volatility(0.2, 0.03, 4)
            draw.assert_called_once_with(np.log(0.2), 0.03, 4)

    def test_large_finite_results_have_a_finite_spread(self):
        self.assertEqual(valuation_std([1e250, -1e250]), 1e250)
        self.assertAlmostEqual(
            valuation_std([-5.0, 3.0, 1.0]), np.std([-5.0, 3.0, 1.0])
        )
        self.assertEqual(valuation_std([0.0, 0.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
