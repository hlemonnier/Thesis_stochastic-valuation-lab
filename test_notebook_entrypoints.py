"""Existing notebook calls must retain scalar PVs and the case study's array shape."""

import unittest

import numpy as np
import pandas as pd

import activision_microsoft_valuation as case
import monte_carlo_pipeline as annual
import valuation_no_brownian as single


class NotebookTest(unittest.TestCase):
    def test_existing_signatures_discount_flat_cash_once_per_forecast_year(self):
        company = pd.DataFrame(
            [
                {
                    "gvkey": 1,
                    "fcf": [1200.0] * 3,
                    "volatility": 0.0,
                    "average_interest_rate": 0.02,
                }
            ]
        )
        five_years = sum(1200 / 1.05**year for year in range(1, 6))
        for trials in (1, 100):
            self.assertAlmostEqual(
                annual.monte_carlo_simulation(company, trials), five_years
            )
            self.assertAlmostEqual(
                annual.jump_diffusion_simulation(company, trials, 0, 0, 0), five_years
            )
            # Original one-year entry points take a percentage rate.
            self.assertAlmostEqual(
                single.monte_carlo_simulation(company, trials, 2), 1200 / 1.05
            )
            self.assertAlmostEqual(
                single.jump_diffusion_simulation(company, trials, 2, 0, 0, 0),
                1200 / 1.05,
            )
            self.assertAlmostEqual(
                single.monte_carlo_simulation(company, trials, 2, scale_factor=1000),
                1_200_000 / 1.05,
            )

    def test_case_study_returns_one_amount_and_rate_per_trial(self):
        rows = pd.DataFrame(
            {"gvkey": ["012141"], "fcf": [1200.0], "volatility": [0.25]}
        )
        cash, rates, vol = case.monte_carlo_simulation(rows, 16, 2)
        for vector, value in ((cash, 1200), (rates, 0.02), (vol, 0.25)):
            self.assertEqual(len(vector), 16)
            np.testing.assert_allclose(vector, value)
