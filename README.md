# Stochastic valuation lab

[![Checks](https://github.com/hlemonnier/Thesis_stochastic-valuation-lab/actions/workflows/valuation.yml/badge.svg?branch=main)](https://github.com/hlemonnier/Thesis_stochastic-valuation-lab/actions/workflows/valuation.yml) · [MIT license](LICENSE)

How wide is the range of plausible cash-flow outcomes when two models agree on the expected value? This M&A thesis project compares diffusion and jump-diffusion scenarios across **6,216 companies** and includes a Microsoft–Activision Blizzard case study.

[Valuation formulas](cash_flow_valuation.py) · [Company panel](monte_carlo_pipeline.py) · [Microsoft and Activision Blizzard](activision_microsoft_valuation.py)

## Reproduce the offline results

Use Python 3.12. The two examples below read the bundled workbooks without a WRDS connection.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -W error activision_microsoft_valuation.py --workbook m_and_a_data.xlsx --no-plots
```

The direct one-year present value is **39,795.8 in the input units** for the paired observations from 2015 through 2022. The simulated mean fluctuates around this reference. This retrospective calculation leaves out deal synergies and terminal value.

### Run all companies

```bash
python -W error monte_carlo_pipeline.py --no-plots --output valuations.csv
```

Start with `expected` for the direct present value. Use the simulation percentiles to see how widely the outcomes vary.

Omit `--no-plots` for charts. The CSV is optional and must be a new file. The default run uses 10,000 paths per company, seed 42, five forecast years and zero expected growth. For a different scenario, try `--years 3 --growth 0.02 --trials 20000 --seed 7`. The core calculations take annual decimal rates.

The bundled `m_and_a_data.xlsx` contains 49,181 observations covering 6,216 companies. Use the same input monetary unit throughout. Each row of the output corresponds to one `gvkey`.

| Column | Meaning |
| --- | --- |
| `expected` | Direct discounted cash-flow sum for the forecast period |
| `basic`, `jump` | Arithmetic means of the individual simulated present values |
| `basic_p05`, `basic_p95` | 5th and 95th percentiles across diffusion paths |
| `jump_p05`, `jump_p95` | The same percentiles with jumps |

The two models share an expected value by construction. A difference between their sample means is simulation noise. The report counts departures of more than 5% from the direct calculation and lists up to ten company IDs with departures above 50%. High dispersion can make a finite sample miss rare outcomes. Use the direct value to compare expectations. Use the path percentiles to compare risk. The cross-company percentiles describe the sample of firms.

## Cash-flow calculation

The workbook uses operating cash flow less capital spending as a free-cash-flow proxy. The scripts group listings within each fiscal year, check that they agree on cash flow, average volatility and rates within that year, then weight each year equally. The latest annual cash flow is the observed starting amount. One observation suffices for the multi-year scenario. Flat, zero and negative histories are allowed. Multiplicative shocks preserve the starting sign, so this scenario cannot model a turnaround from losses.

Let $F_0$ denote the latest cash flow, $T$ the common horizon, $g$ annual expected growth and $r$ the annual discount rate. The expected present value is

$$
V = \sum_{t=1}^{T} F_0 \left(\frac{1+g}{1+r}\right)^t .
$$

Year one is the first forecast payment. For example, two annual payments of 100 discounted at 5% give $100/1.05 + 100/1.05^2 = 185.94$ to two decimals. Repeating the same path leaves that value unchanged. Changing from thousands to individual currency units multiplies it by 1,000.

The simplified discount rate is $r = r_f + 0.6(0.05)$. It assumes 60% equity with unit beta and a 5% premium, plus 40% debt at the risk-free rate. The annual panel uses the firm's historical mean Treasury rate. The source `treasury_1y_bill_rate.xls` uses percentages, which are divided by 100 once on import. The cached workbook already stores decimals.

These assumptions value only the stated forecast period. There is no terminal value, capital structure calibration, tax adjustment or synergy premium. The cash-flow proxy does not adjust for all financing flows. A full enterprise or equity valuation would require matching the cash-flow definition and cost of capital, as described in [Damodaran's introduction to valuation](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/background/valintro.htm).

### Annual shocks

The model uses annualized stock-return dispersion $v$ as a proxy for the coefficient of variation of a one-year cash-flow multiplier. This is a scenario assumption. It gives log variance $s^2 = \log(1+v^2)$ by the [lognormal moment identity](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3669.htm). Each path starts at $F_0$ and advances annually with independent standard normal innovations $Z_t$.

$$
F_t = F_{t-1}(1+g)\exp(s Z_t - s^2/2).
$$

The paired jump path uses the same diffusion draws and multiplies each annual step by

$$
\exp\left(N_t m + \sqrt{N_t}\,d U_t - \lambda\left(e^{m+d^2/2}-1\right)\right).
$$

Here $N_t$ is Poisson with annual intensity $\lambda=0.1$, $U_t$ is an independent standard normal, and the log jump mean and standard deviation are $m=0.05$ and $d=0.10$. The last term makes the expected multiplier one. These are illustrative [jump-diffusion scenarios](https://uk.mathworks.com/help/finance/merton.html). They use dimensionless shocks. No cash amount enters an exponential.

Discount each year's simulated cash flow at $(1+r)^t$, sum across years within each path, then average the resulting path values. Sensitivity plots show changes in the central 90% path interval width. Only the log histogram omits values at or below −1.

## Other workflows

### One-year cash flows

Set `MNA_MONTHLY_WORKBOOK` to a separate file with `Final Data` and `Interest Rate Data` sheets, then run `python valuation_no_brownian.py --no-plots`. The latter sheet needs `date` and decimal `rate` for every month of each calendar year. Compound the twelve returns and average the annual rates. The original screen requires at least three distinct fiscal years and mean cash flow above 1,000 in the source unit. This variant draws a normal cash flow with the historical mean and 1.2 times the population SD, with or without the proportional jump factor. The default is one million trials per company.

### Microsoft and Activision Blizzard

The offline case uses fiscal years present for both companies during 2015–2023 and the corresponding Treasury rates. It draws independent one-year cash flows using each firm's mean and 1.2 times its sample SD. It adds the two discounted flows within each trial. The result is a retrospective illustration. It includes information unavailable at the announcement date.

### Stock prices

Run `python ml_and_simulation_pipeline.py` for the separate stock-price and random-forest comparison. Both forecasts advance the same number of years, then multiply terminal price by reported shares. Market capitalization has units of price times the share-count unit. These future amounts are distinct from discounted cash flows. Dispersion around a simulation's own mean measures spread. It cannot establish forecast accuracy. The separate `valuation_visualisation.py` uses generated example data.

### Notebook calls

The two cash-flow panel scripts still expose `monte_carlo_simulation` and `jump_diffusion_simulation` for one company row with a chronological list of cash flows. The annual Treasury model uses the row's decimal rate. The older one-year and case-study calls take `average_annualized_rate` as a percentage, so pass `2` for 2%. The one-year model defaults to `scale_factor=1`. Set an explicit factor only for a unit conversion. For new work, use the annual decimal rates accepted by `cash_flow_valuation.py`. Importing the scripts does not connect to WRDS.

## Data access and scope

The offline commands use the checked-in workbooks. A missing input workbook in either cash-flow panel triggers a WRDS refresh. The case study uses WRDS monthly rates when run without `--workbook`. A refresh requires a configured WRDS account with dataset access. Set `WRDS_USERNAME` if needed and keep credentials outside the repository. Use a separate directory for refreshes to preserve the published inputs. The annual and monthly caches have different rate sources.

Tests check arithmetic, unit changes, annual timing, compound jumps, flat and signed cash flows, duplicate listings, the stock forecast horizon and the full workbook. They establish numerical behavior under the assumptions. They do not validate transaction prices or expected investment returns.

## Contributing

Run `python -W error -m unittest discover -v` and both offline examples before submitting changes. For a change to a formula, include a hand-calculated example specifying the horizon, rate convention and monetary unit. Keep refreshed workbooks out of pull requests.

[Cite the software](CITATION.cff) · © 2025 Hugo L. · [MIT license](LICENSE)

The software license covers the code. Consult the original data providers for terms governing their datasets.
