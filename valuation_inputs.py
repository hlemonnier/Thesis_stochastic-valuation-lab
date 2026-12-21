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


def wrds_connection():
    """Only import WRDS when a live refresh is requested."""
    import os
    from contextlib import closing

    import wrds

    return closing(wrds.Connection(wrds_username=os.environ.get("WRDS_USERNAME", "")))


def monthly_returns(conn):
    return conn.raw_sql("""
        SELECT date, rf AS rate
        FROM ff.factors_monthly
        WHERE date BETWEEN '2015-01-01' AND '2023-12-31'
    """)


def retrieve_company_data(conn, sample_percentage):
    """Same WRDS sample for both workbook formats."""
    if not 0 < sample_percentage <= 100:
        raise ValueError("The company sample must be in (0, 100]")
    companies = conn.raw_sql("SELECT gvkey, conm FROM comp.company").dropna()
    sample = companies.sample(frac=sample_percentage / 100, random_state=1)
    if sample.empty:
        raise ValueError("The company sample is empty")
    securities = conn.raw_sql(
        """
        SELECT DISTINCT permno, comnam
        FROM crsp.msenames
        WHERE comnam IN %(names)s
        """,
        params={"names": tuple(sample["conm"].unique())},
    )
    links = sample.merge(securities, left_on="conm", right_on="comnam")
    if links.empty:
        raise ValueError("No matching CRSP securities for the company sample")

    flows = conn.raw_sql(
        """
        SELECT gvkey, datadate, fyear, oancf, capx
        FROM comp.funda
        WHERE gvkey IN %(keys)s
          AND indfmt='INDL' AND datafmt='STD'
          AND popsrc='D' AND consol='C'
          AND fyear BETWEEN 2015 AND 2023
        """,
        params={"keys": tuple(links["gvkey"].drop_duplicates().tolist())},
    )
    flows["fcf"] = flows["oancf"] - flows["capx"]
    returns = conn.raw_sql(
        """
        SELECT permno, date, ret
        FROM crsp.dsf
        WHERE permno IN %(ids)s
          AND date BETWEEN '2015-01-01' AND '2023-12-31'
        """,
        params={"ids": tuple(int(x) for x in links["permno"].dropna().unique())},
    )
    returns["year"] = pd.to_datetime(returns["date"]).dt.year
    volatility = annual_volatility(returns).rename(columns={"year": "fyear"})
    # Preserve the source rows and leave the one-observation-per-year rule
    # to fiscal_history, which is also used for existing workbook caches.
    stock_years = volatility.merge(
        links[["permno", "gvkey"]].drop_duplicates(), on="permno"
    )
    return flows.merge(stock_years, on=["gvkey", "fyear"], how="left"), links
