"""Financial invariants and boundary cases for the published scripts.

Changing units must rescale the outcome once, and repeating trials must leave
a deterministic PV unchanged. Year zero is already observed. Flat, single-year
and signed histories are valid. Multiple listings cannot add fiscal years.
"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from activision_microsoft_valuation import combined_paths
from cash_flow_valuation import (
    JumpRisk,
    annual_rate,
    discount_rate,
    expected_pv,
    one_year_paths,
    pv_paths,
    value_panel,
)
from ml_and_simulation_pipeline import (
    geometric_brownian_motion,
    machine_learning_stock_price_prediction_distribution,
    monte_carlo_valuation_stock,
)
from valuation_no_brownian import annual_panel


def financial_rows():
    return pd.DataFrame(
        {
            "gvkey": [1, 2, 1, 1, 1],
            "fyear": [2022, 2021, 2021, 2022, 2020],
            "fcf": [2400.0, -75.0, 1800.0, 2400.0, 1800.0],
            "average_interest_rate": [0.02] * 5,
            "volatility": [0.0] * 5,
        }
    )


class CashFlowTest(unittest.TestCase):
    def test_end_of_year_cash_flows_and_discounting(self):
        self.assertAlmostEqual(discount_rate(0.02), 0.05)
        for fcf in (0, 50, -20):
            for rate in (0.0, 0.05, -0.02):
                direct = sum(fcf * (1.03 / (1 + rate)) ** year for year in (1, 2, 3))
                self.assertAlmostEqual(
                    expected_pv(fcf, rate, years=3, growth=0.03), direct
                )
                for trials in (1, 17):
                    basic, jump = pv_paths(
                        fcf,
                        0,
                        rate,
                        years=3,
                        growth=0.03,
                        trials=trials,
                        jumps=JumpRisk(0),
                    )
                    self.assertEqual(len(basic), trials)
                    np.testing.assert_allclose(basic, direct)
                    np.testing.assert_array_equal(jump, basic)

    def test_shocks_are_dimensionless_and_shared_by_both_models(self):
        paths = pv_paths(125, 0.3, 0.05, seed=7)
        larger = pv_paths(125_000, 0.3, 0.05, seed=7)
        np.testing.assert_allclose(larger, np.asarray(paths) * 1000)
        np.testing.assert_array_equal(pv_paths(125, 0.3, 0.05, seed=7), paths)
        no_jumps = pv_paths(125, 0.3, 0.05, seed=7, jumps=JumpRisk(0))
        for series in no_jumps:
            np.testing.assert_array_equal(series, paths[0])
        self.assertGreater(np.std(paths[1] - paths[0]), 0)

    def test_compensated_multiple_jumps_match_independent_moments(self):
        # The annual diffusion multiplier has mean one and CV 0.25. For the
        # compound-Poisson factor, E[J²] = exp(lambda * E[(exp(Y)-1)²]).
        lam, mu, sigma = 1.8, 0.1, 0.16
        basic, jump = pv_paths(
            1.0,
            0.25,
            0,
            years=1,
            seed=13,
            trials=200_000,
            jumps=JumpRisk(lam, mu, sigma),
        )
        self.assertAlmostEqual(np.std(basic), 0.25, delta=0.004)
        moment = np.exp(2 * mu + 2 * sigma**2) - 2 * np.exp(mu + sigma**2 / 2) + 1
        variance = (1 + 0.25**2) * np.exp(lam * moment) - 1
        self.assertAlmostEqual(np.var(jump), variance, delta=0.008)
        for estimates in (basic, jump):
            self.assertAlmostEqual(estimates.mean(), 1, delta=0.006)

    def test_invalid_inputs_and_overflow_fail_loudly(self):
        for kwargs in ({"years": 0}, {"trials": 0}, {"growth": -1}, {"growth": np.nan}):
            with self.assertRaises(ValueError):
                pv_paths(1, 0, 0, **kwargs)
        for args in ((1, 0.2, -1), (np.inf, 0, 0), (1, -0.1, 0), (1, np.nan, 0)):
            with self.assertRaises(ValueError):
                pv_paths(*args)
        for args in ((-1,), (1, np.nan), (1, 0, -0.1)):
            with self.assertRaises(ValueError):
                JumpRisk(*args)
        with self.assertRaises((ValueError, FloatingPointError)):
            pv_paths(1e308, 0, 0, years=2, growth=1)

    def test_multiple_listings_single_year_and_sort_order(self):
        rows = financial_rows()
        result = value_panel(rows, trials=8, years=1, jumps=JumpRisk(0))
        self.assertEqual(list(result.index), [1, 2])
        for column in ("expected", "basic", "jump"):
            np.testing.assert_allclose(result[column], np.array([2400, -75]) / 1.05)
        rows["volatility"] = [0.1, 0.5, 0.4, 0.3, 0.6]
        collapsed = rows.drop(index=3).copy()
        collapsed.loc[0, "volatility"] = 0.2
        a = value_panel(rows, trials=64)
        b = value_panel(collapsed.iloc[::-1], trials=64)
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(
            a.loc[[2]], value_panel(rows.iloc[[1]], trials=64)
        )
        rows.loc[3, "fcf"] = 9999
        with self.assertRaisesRegex(ValueError, "conflicting"):
            value_panel(rows)

    def test_monthly_rates_compound_as_decimals_and_require_complete_years(self):
        rates = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=24, freq="MS"),
                "rate": [0.01, -0.005] * 6 + [0.0] * 12,
            }
        )
        self.assertAlmostEqual(annual_rate(rates), ((1.01 * 0.995) ** 6 - 1) / 2)
        for bad in (
            rates.iloc[:11],
            pd.concat([rates, rates.iloc[:1]]),
            rates.assign(rate=-1),
        ):
            with self.assertRaises(ValueError):
                annual_rate(bad)

    def test_one_year_and_combination_keep_trials_in_cash_units(self):
        for n in (1, 64):
            basic, jump = one_year_paths(1800, 0, 0.05, trials=n, jumps=JumpRisk(0))
            np.testing.assert_allclose(basic, 1800 / 1.05)
            np.testing.assert_array_equal(basic, jump)
            rows = financial_rows()
            rows.loc[rows.gvkey == 1, "fcf"] = 1800
            panel = annual_panel(rows, 0.02, trials=n, jumps=JumpRisk(0))
            self.assertEqual(panel.index.tolist(), [1])
            for name in ("basic", "jump"):
                self.assertAlmostEqual(panel.loc[1, name], 1800 / 1.05)
            combined = combined_paths([1800] * 3, [-75], 0.02, trials=n)
            self.assertEqual(combined.shape, (n,))
            np.testing.assert_allclose(combined, (1800 - 75) / 1.05)
        varied = combined_paths([10, 20], [40, 50], 0.02, trials=20_000, seed=7)
        self.assertAlmostEqual(varied.mean(), 60 / 1.05, delta=0.25)
        self.assertGreater(np.ptp(varied), 0)
        original = one_year_paths(100, 8, 0.05, seed=4)
        scaled = one_year_paths(100_000, 8000, 0.05, seed=4)
        np.testing.assert_allclose(scaled, np.asarray(original) * 1000)

    def test_plotted_prices_start_at_observation_and_forecast_noise_scales(self):
        # The price chart must start before any innovations. Replaying a flat
        # training panel in cents must give the same paths after conversion.
        original = np.random.get_state()
        self.addCleanup(np.random.set_state, original)
        np.random.seed(123)
        time, prices = geometric_brownian_motion(50, 3, 0.05, 0.3, 64)
        self.assertEqual(time[0], 0)
        self.assertEqual(prices[0], 50)
        self.assertEqual(time[-1], 3)

        def forecast(price):
            data = pd.DataFrame(
                {
                    "gvkey": 1,
                    "fyear": range(2008, 2024),
                    "average_price": price,
                    "volatility": 0.3,
                    "average_interest_rate": 0.05,
                }
            )
            np.random.seed(42)
            _, values = machine_learning_stock_price_prediction_distribution(
                data, 1, num_simulations=8, T=2
            )
            return values

        dollars = forecast(50.0)
        self.assertGreater(np.ptp(dollars), 0)
        np.testing.assert_allclose(forecast(5000.0), 100 * dollars)

    @patch("matplotlib.pyplot.show")
    def test_stock_forecast_has_the_same_number_of_years_as_the_ml_forecast(
        self, _show
    ):
        rows = financial_rows().iloc[[0]].assign(csho=12, average_price=100)
        values, prices, _ = monte_carlo_valuation_stock(rows, 1, num_simulations=2, T=3)
        np.testing.assert_allclose(prices[0], 100 * 1.02 ** np.arange(1, 4))
        np.testing.assert_allclose(values, 1200 * 1.02**3)


if __name__ == "__main__":
    unittest.main()
