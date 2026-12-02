# Neural-Index-Tracking-and-Three-Factor-Index-Enhancement

Can a 50-stock portfolio track a broad equity index, and can a return forecast improve that same portfolio after fees? This project builds a monthly equal-weight benchmark from historical S&P 500 constituents, trains a neural network to select stocks, and uses a Barra-style risk model to set their weights. The enhancement experiment changes only the return forecast. Both portfolios hold stocks from the same shortlist and trade under the same constraints.

**Main result.** On the 22-month test, neural selection reduced annualized tracking error from **5.57% to 4.18%** relative to a rules-based selector using the same risk optimizer. The three-factor forecast had positive stock-ranking ability, but its portfolio earned **2.65 basis points per year less** than the matched passive tracker after costs.

## How the strategy trades

1. **Construct the benchmark.** At each month-end close, assign equal weight to the members of the index on that date with an existing price mark. This custom benchmark differs from the capitalization-weighted S&P 500. SPY supplies a market-return proxy for risk estimation.
2. **Select 50 stocks.** Distribute the stock slots across industries using their benchmark weights. A shared neural network scores stocks using trailing industry-relative tracking error, market beta, volatility and liquidity. It learns from portfolio tracking deviations and turnover. Average the scores of three fitted networks, then take the highest-scoring stocks within each industry's quota.
3. **Size the positions.** Estimate stock covariance from industry exposures, four style exposures (beta, volatility, momentum and liquidity), and stock-specific residual risk. The long-only optimizer balances benchmark-relative risk and trading costs while matching the benchmark's industry weights. The passive tracker uses a zero return forecast. The enhanced tracker uses the three signals below under the same tracking-risk ceiling.
4. **Execute and account for costs.** Trade at the next trading close after the decision. Charge 5 bp per dollar traded and let holdings drift between rebalances.

## The three Alpha signals

| Signal | What earns a higher score |
| --- | --- |
| Fresh ROA improvement | A stronger year-over-year improvement in trailing return on assets than industry peers. The filing activates the signal for 21 trading sessions. |
| Change in free cash flow yield | A larger rise over 12 months in the company's free cash flow yield. Each yield uses the annual operating cash flow less capital expenditure available at that date, divided by estimated market capitalization. Rank the change within industry. |
| Change in option-implied skew | A larger one-month increase in 30-day, 25-absolute-delta **call IV minus put IV**. Interpolate each leg from dated option quotes and rank the change within industry. |

The monthly return forecast is **0.001 × (ROA score + FCF score + IV score) / 3** before the existing portfolio tilt multiplier. These weights apply to signal scores. The optimizer determines stock weights. Missing FCF or option observations receive zero tilt, and the other signals retain their one-third weights.

## Factor discovery and selection

The discovery notebook compares interpretable formulas using monthly within-industry Rank IC, the correlation between signal ranks and subsequent holding-return ranks. Monthly ICIR divides the mean IC by its sample standard deviation. An IC-guided search gives stronger historical candidates more opportunities for related variants and compares them with a uniform search at the same budget.

The valuation, analyst EPS revision and option-information study evaluated **nine formulas**. It used 59 training months, 23 validation months and 22 test months. Eight formulas had enough training history to enter observation. Admission required test Rank IC of at least **0.03**, monthly ICIR of at least **0.30**, sufficient breadth in at least **18 of 22 months**, and at least **50% average stock coverage**. None qualified.

The three-factor backtest separately asks what would have happened if the two new signals with positive test IC had been added to fresh ROA. FCF-yield change had IC **0.0400** and ICIR **0.233**. The change in option skew had IC **0.0446** and ICIR **0.128**, with sufficient breadth in only **5 of 22 months**. Their observed test results motivated this combination, so the same period provides a retrospective comparison. The notebook keeps the dated admission-policy portfolio available as a separate control.

## Backtest results

January 2025 through October 2026. Returns include trading costs. Net active return and tracking error use the custom equal-weight benchmark. The final column measures what the Alpha forecast added to the 50-stock passive tracker.

| Portfolio | Mean Rank IC | Monthly ICIR | Net Sharpe | Net active return/yr | Tracking error/yr | Gain vs passive/yr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Neural + Barra passive tracker | — | — | 1.1835 | +1.865% | 4.180% | 0.00 bp |
| Fresh ROA only | 0.0728 | 0.391 | 1.1862 | +1.885% | 4.195% | +1.99 bp |
| Three-factor enhancement | 0.0560 | 0.405 | 1.1829 | +1.839% | 4.193% | −2.65 bp |

The three-factor portfolio trailed ROA alone by **4.65 bp/year**. Reducing the ROA allocation from full size to one third contributed −2.524 bp/year. FCF and option skew contributed −0.403 and −1.721 bp/year, averaging their marginal contributions across both addition orders. The paired 95% interval for the total difference was **−20.76 to +9.93 bp/year**. In the January 2023–November 2024 validation window, the difference was −0.34 bp/year. Net Sharpe uses daily total returns and a zero risk-free rate.

## Reproduce the results

Keep these three files in the same directory. The notebooks contain the frozen data snapshots and executed tables.

| File | Role |
| --- | --- |
| [interpretable_alpha_discovery.ipynb](interpretable_alpha_discovery.ipynb) | Builds dated signals, evaluates individual formulas, applies the admission rules and writes the factor panel. |
| [alpha_panel.parquet](alpha_panel.parquet) | Connects the notebooks by decision date and security. Includes the original shortlist, individual signal values and dated forecasts. |
| [barra_neural_index_tracking.ipynb](barra_neural_index_tracking.ipynb) | Builds the benchmark, runs the tracker and simulates enhancement. Section 13 contains the three-factor comparison, attribution and relative-wealth curves. |

Use Python 3.12 and a Jupyter kernel in the project directory. A CPU is sufficient. The following commands install the research dependencies and start JupyterLab.

```bash
python -m pip install jupyterlab numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 scikit-learn==1.8.0 clarabel==0.11.1 pyarrow==26.0.1 matplotlib threadpoolctl
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m jupyterlab
```

With the supplied panel, run all cells of the tracking notebook to reproduce the portfolio comparison. To rebuild the signals as well, run all cells of the discovery notebook first, then run the tracker against the regenerated panel. Both runs use the embedded snapshots without API credentials.

**Data and related work.** The study uses historical constituent and price data, SEC filings, dated analyst consensus estimates and equity option quotes. Source revisions and checksums are recorded in the notebooks. [Market data](https://github.com/Johnbrick123/sp500-data) · [SEC Companyfacts](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) · [Earnings estimates](https://www.dolthub.com/repositories/post-no-preference/earnings) · [Option chains](https://www.dolthub.com/repositories/post-no-preference/options) · [Neural tracking reference](https://github.com/hamidreza-rhz/Index-tracking-portfolio-optimization-using-deep-learning) · [Barra-style risk model reference](https://github.com/maxwellhanks/Barra-style-multi-factor-equity-risk-model)
