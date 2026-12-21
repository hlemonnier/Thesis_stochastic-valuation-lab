"""Offline end-to-end checks for the scripts and their different data frequencies."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from monte_carlo_pipeline import run_valuation
from valuation_no_brownian import run_monthly


class WorkbookTest(unittest.TestCase):
    def test_published_panel_keeps_every_company_and_source_file(self):
        path = Path(__file__).with_name("m_and_a_data.xlsx")
        digest = hashlib.sha256(path.read_bytes()).digest()
        result = run_valuation(path, trials=32, seed=3)
        self.assertEqual(len(result), 6216)
        self.assertTrue(result.index.is_unique)
        self.assertTrue(np.isfinite(result.to_numpy()).all())
        self.assertTrue((result.expected < 0).any())
        for model in ("basic", "jump"):
            self.assertTrue((result[f"{model}_p05"] <= result[f"{model}_p95"]).all())
        self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), digest)
        with self.assertRaisesRegex(ValueError, "Interest Rate Data"):
            run_monthly(path, trials=2)

    def test_monthly_workbook_recomputes_rates_and_deduplicates_before_screening(self):
        data = pd.DataFrame(
            {
                "gvkey": [1, 1, 1, 2, 2, 2, 3, 3, 3],
                "fyear": [2020, 2021, 2022, 2020, 2021, 2021, 2020, 2021, 2022],
                "fcf": [1500] * 6 + [1000] * 3,
                "average_interest_rate": [9.5] * 9,
            }
        )
        monthly = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=12, freq="MS"),
                "rate": [0.01] * 12,
            }
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "monthly.xlsx"
            with pd.ExcelWriter(path) as book:
                data.to_excel(book, sheet_name="Final Data", index=False)
                monthly.to_excel(book, sheet_name="Interest Rate Data", index=False)
            result = run_monthly(path, trials=100)
        self.assertEqual(result.index.tolist(), [1])
        self.assertAlmostEqual(result.loc[1, "basic"], 1500 / (1.01**12 + 0.03))


if __name__ == "__main__":
    unittest.main()
