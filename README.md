# A-Share Multi-Factor Stock Selection Strategy

**English** | [中文](README.zh-CN.md) | [Changelog](CHANGELOG.md)

## About

Final project for **Quantitative Trading: Theory and Practice**, an elective in the Department of Mathematics, taken as an auditing student. Two-person team: I designed the strategy and wrote all the research and backtest code; my teammate produced the presentation materials.

## TL;DR

- Built a long-only A-share multi-factor strategy from 470 price-volume candidates: full-sample IC/ICIR screen down to 40 → Optimizer 1 fixes 4 factors → ICIR-weighted composite → IVar weights within Top 100, month-end rebalancing at 0.002 one-way cost.
- 2020–2025 validation period: +89.46% cumulative, 11.24% annualized, Sharpe 0.543, max drawdown -26.43%, beating CSI 300 by 8.75pp and CSI 500 by 5.54pp.
- **Honest conclusion:** FF3 alpha is -0.10% (p=0.967, not significant). The excess return is market and small-cap style beta — a small-cap style-enhanced β+ portfolio, not genuine stock-selection alpha.
- 2020–2025 is a validation period, not out-of-sample, because K, TopN and the 40-factor screen all used it. The only untouched data is the pre-registered 2026 test: **−11.23% cumulative, −13.32% annualized, Sharpe −0.601, max drawdown −19.07%, versus CSI 300 at −12.58%, so excess is only +1.35pp; FF3 alpha +5.12% with p=0.368 (not significant).** Absolute return is negative, the excess sits inside the noise band, and the sample covers only 10 months.

The strategy uses price-volume factors as its alpha source and runs a **long-only active** book that keeps benchmark beta and targets excess return over the CSI 300 (with the CSI 500 as a comparison benchmark). A market-neutral branch was fully evaluated but not adopted: hedging removes only about 16% of the variance, and a 4% annual basis consumes the remaining return (see docs/strategy.md section 14.4).

This repository implements the data pipeline, factor tests, single-factor baseline, fixed/rolling multi-factor models, Optimizer 1's heuristic screening with λ shrinkage, and Optimizer 2's eight capital-allocation methods.

> **2026-11 main strategy (Plan A):** 470 factors → screened to 40 → Optimizer 1 (|ICIR|≥0.5, K=4 best) → fixed factor set → Optimizer 2 IVar → Top 100. FF3 R²=0.916 confirms the return is essentially market/size style, and the 15% annualized target is not met. The factor-count sweep shows K=4 is best and K>10 worse; relaxing the "≤10 factors" constraint to a 40-factor XGBoost reaches 11.61% with deeper drawdown (Appendix, Section 15). K/TopN sensitivity is in [docs/strategy.md 12.4](docs/strategy.md); holdings are in `results/main_strategy/holdings_main.xlsx` (no weight heatmap).

## Contents

- [Changelog](CHANGELOG.md)
- [Results Summary](#results-summary)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Data Notes](#data-notes)
- [Strategy Highlights](#strategy-highlights)
- [2026 Pure Out-of-Sample Test (Pre-registered)](#2026-pure-out-of-sample-test-pre-registered)
- [Known Limitations](#known-limitations)
- [Progress](#progress)

## Results Summary

> **Current main strategy: fixed K=4 + ICIR factor weights + IVar stock weights + Top 100.** This section presents only the final configuration and its direct controls. Earlier 38-factor, Top 10, S7, WorldQuant-only Top 30 and similar results are historical experiments, not current performance.

Common backtest conventions: factors are selected on 2015–2019 and then frozen; 2020-01-23 to 2025-12-31 is the **validation period**, covering 72 periods. Rebalancing is monthly, transaction cost is 0.002 one-way, positions are long-only, and every strategy uses the same tradable universe. CSI 300 and CSI 500 are both comparison benchmarks. See [`results/main_strategy/final_compare.csv`](results/main_strategy/final_compare.csv) for full metrics and [`results/main_strategy/holdings_main.xlsx`](results/main_strategy/holdings_main.xlsx) for monthly holdings.

> **Why "validation period" rather than "out-of-sample":** the factor count K, the holdings count TopN and several penalty parameters were chosen by comparing results on this same window, and the initial screen of 40 candidates used full-sample IC. The data therefore participated in model selection and is not a pure out-of-sample test. The only pure out-of-sample evidence is the [2026 test](#2026-pure-out-of-sample-test-pre-registered).

### Main Strategy Performance (Validation Period, 2020–2025)

| Portfolio | Cumulative | Annualized | Annualized vol | Sharpe | Max drawdown | Excess vs CSI 300 | Excess vs CSI 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fixed K=4 + IVar Top 100 (main)** | **+89.46%** | **11.24%** | 20.71% | **0.543** | **-26.43%** | **+8.75pp** | **+5.54pp** |
| Rolling K=4 + IVar Top 100 | +63.13% | 8.50% | 20.21% | 0.420 | -33.48% | +6.01pp | +2.80pp |
| CSI 300 | +15.64% | 2.49% | 18.37% | 0.135 | -39.92% | — | — |
| CSI 500 | +38.82% | 5.70% | 20.69% | 0.275 | -36.96% | — | — |

![Strategy NAV, drawdown, relative NAV and annual return/excess](results/main_strategy/nav_drawdown_annual_en.png)

This dashboard covers the 2020–2025 validation period. The upper-left panel plots strategy and benchmark NAVs, with dashed relative-NAV lines (strategy NAV divided by benchmark NAV; above 1 means cumulative outperformance). The lower-left panel shows drawdowns for all three series. The right panels show annual returns and annual excess returns (strategy return minus benchmark return, in pp). All inputs are month-end returns with a 0.2% one-way fee. The underlying data are in `results/main_strategy/annual_returns_excess.csv`; reproduce with `baseline/plot_nav_drawdown_annual.py`. Negative-excess years remain visible: the strategy trailed CSI 300 in 2020 and 2024, and slightly trailed CSI 500 in 2020 and 2025, so it should not be described as outperforming every year.

> **First-period convention:** 2020-01-23 is the initialization and NAV-normalization date, not a full return month. Strategy PnL uses the previous period's holdings, while benchmark returns use consecutive NAV observations. The first actual return interval is therefore 2020-01-23 through 2020-02-28 and is reported in February. January's `-` for benchmarks and `0.0%` for the strategy do not indicate missing market data. The 2020 annual figure compounds the subsequent 11 return periods and is not a full calendar year.

![Combined NAV and drawdown panels for the Top-100 main strategy and Top-30 XGBoost appendix](results/main_strategy/main_vs_xgb_top30_en.png)

> **How to read the panels:** the left column shows the **fixed K=4 + ICIR + IVar Top 100 main strategy**, CSI 300 and CSI 500 from the result table; the right column shows the **40-factor XGBoost + Top 30 appendix** under four stock-weighting methods. Both use the 2020–2025 validation window and a 0.002 one-way fee, but factor composition and holdings counts differ, so this is not a single-variable ablation of one model. See `nav_compare.png` and `drawdown.png` for the separate fixed/rolling control.

The fixed factor set beats annual rolling reselection on return, Sharpe and drawdown, suggesting that frequent reselection tends to chase decayed signals. The main strategy beats both benchmarks with a smaller drawdown, but **does not reach the 15% annualized-return target**.

### Offensive/Defensive Profile: Relatively Defensive β+

β+ describes the source of return, not whether a portfolio is offensive or defensive. Using the 71 shared months from February 2020 through December 2025 (beta is estimated from monthly returns against each benchmark, not the FF3 MKT loading):

| Metric | vs CSI 300 | vs CSI 500 |
| --- | ---: | ---: |
| Monthly-return beta | 0.82 | 0.86 |
| Up capture | 85.6% | 94.8% |
| Down capture | 54.0% | 76.2% |
| Win rate in benchmark down months | 73.0% | 66.7% |

The strategy captures roughly 86%–95% of benchmark upside but only 54%–76% of downside, with a much shallower maximum drawdown. Its relative performance therefore comes mainly from **losing less in falling markets rather than amplifying rising markets**.

This is only defensive relative to the benchmarks, not low risk in absolute terms. The strategy remains fully invested, annualized volatility is still 20.71%, and small-cap liquidity tail risk remains: it lost 16.7% in January 2024 versus 6.3% for CSI 300. The accurate description is **“relatively defensive against the benchmarks, with material absolute risk”**, not capital-protected or absolutely defensive. Reproduce with `baseline/plot_monthly_returns_table.py`; metrics are saved in `results/main_strategy/style_positioning.csv`.

### The Four Selected Factors

The candidate pool contains 470 factors from Alpha191, Alpha158, Alpha101 and the Tsinghua price-volume library. The full-sample screen requires |mean IC|≥0.05 and |ICIR|≥0.5, leaving 40 factors. Optimizer 1 then uses training-window gates, collinearity constraints and the K sensitivity test to select four. The table reports raw validation-period RankIC; negative-IC factors are sign-reversed during composition, so a negative value does not make them unusable.

| Factor | Type | Mean RankIC | ICIR | Composition sign |
| --- | --- | ---: | ---: | ---: |
| `a101_040` | Alpha101 price-volume signal | +0.066 | +0.95 | +1 |
| `a101_088` | Alpha101 price-volume signal | +0.057 | +0.78 | +1 |
| `alpha_097` | Alpha191 price-volume signal | -0.049 | -0.85 | -1 |
| `a158_cord20` | 20-day price-volume correlation | -0.042 | -0.58 | -1 |

![Monthly RankIC of the four selected factors](results/main_strategy/factor_ic_grid_en.png)

![Annual mean RankIC of the selected factors](results/main_strategy/factor_ic_yearly_heatmap_en.png)

### Sensitivity to Factor Count K and Holdings TopN

With fixed factors, ICIR weights and IVar Top 100, K=4 delivers the highest return and Sharpe. Expanding to ten factors dilutes useful information with weaker signals and collinearity. K=20 has only 15 factors passing the gates and therefore duplicates K=15.

| K | Actual count | Annualized | Sharpe | Max drawdown |
| ---: | ---: | ---: | ---: | ---: |
| **4** | **4** | **11.24%** | **0.543** | **-26.43%** |
| 5 | 5 | 9.92% | 0.494 | -25.66% |
| 6 | 6 | 8.06% | 0.389 | -30.14% |
| 8 | 8 | 6.22% | 0.313 | -29.55% |
| 10 | 10 | 6.25% | 0.305 | -29.40% |
| 15 / 20 | 15 | 8.68% | 0.427 | -24.36% |

![Factor-count sensitivity](results/main_strategy/k_curve_en.png)

With K=4 and IVar fixed, Top 100 has the highest annualized return. Top 200 has a slightly higher Sharpe and shallower drawdown but lower absolute return, so the main strategy uses Top 100.

| TopN | 20 | 30 | 50 | **100** | 150 | 200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Annualized | 4.86% | 5.74% | 7.18% | **11.24%** | 10.42% | 10.97% |
| Sharpe | 0.235 | 0.276 | 0.354 | **0.543** | 0.510 | 0.546 |
| Max drawdown | -28.48% | -29.10% | -27.73% | **-26.43%** | -26.68% | -25.37% |

![Holdings-count sensitivity](results/main_strategy/topn_curve_en.png)

### FF3 Attribution: Beating Benchmarks Does Not Imply Significant Alpha

The main strategy has annualized FF3 alpha of **-0.10%**, with t=-0.04, p=0.967, a 95% confidence interval of approximately [-5.03%, +4.82%], and R²=0.916. The correct conclusion is: **there is no evidence of significant pure alpha; returns come mainly from market and small-cap exposures, making this a small-cap style-enhanced β+ portfolio**. FF3 is an attribution benchmark, not another tradable portfolio; insignificant alpha does not mean the strategy underperforms CSI 300 or CSI 500.

![Main-strategy FF3 alpha and confidence interval](results/main_strategy/ff3_alpha_en.png)

### Return Attribution from Actual Holdings

Monthly cross-sectional regressions on actual holdings decompose portfolio returns into an intercept, four factor contributions and a residual. Values below are arithmetic sums of monthly contributions, not compounded NAV. Factor contributions can be positive or negative; a negative value is a drag over the corresponding period.

| Component | Cumulative contribution | t-stat |
| --- | ---: | ---: |
| `a101_040` | +25.73% | 3.74 |
| `a101_088` | +11.45% | 1.14 |
| `alpha_097` | +13.38% | 2.26 |
| `a158_cord20` | -2.64% | -0.28 |
| Intercept | +70.08% | 1.32 |
| Residual | -28.00% | -2.28 |

The negative contribution from `a158_cord20` is small and statistically insignificant, mainly reflecting decay after 2023. The fixed-factor design does not remove it mid-sample. Full outputs are in [`results/attribution_main/`](results/attribution_main/).

![Cumulative contributions of the four main-strategy factors](results/attribution_main/factor_contrib_bar_en.png)

![Annual exposures of the four main-strategy factors](results/attribution_main/exposure_heatmap_en.png)

### Transaction Costs and Strategy Capacity

Annualized one-way turnover is approximately **22.2x**, so a 0.002 one-way fee reduces annual return by about **4.44%**. Under a square-root market-impact model with k=10bp, robust capacity is approximately **RMB 100–300 million**: estimated net annualized return is 6.56% at RMB 300 million AUM and 2.70% at RMB 1 billion. The strategy is therefore not a scalable public-fund-style product; increasing capacity requires lower turnover rather than more factors.

![Main-strategy capacity analysis](results/capacity/capacity_en.png)

### Appendix: 40-Factor XGBoost (Not the Main Strategy)

XGBoost uses the 40 screened factors to capture nonlinear interactions. Because this violates the final limit of ten factors, it remains an appendix. Its raw label predicts next-month returns directly. Squared error gives extreme-return samples larger losses and gradients, while Top 30 selection by predicted return does not directly penalize volatility; the high-score portfolio can therefore concentrate in high-beta names. This does not mean the model unconditionally prefers every high-volatility stock. Concentrated Top 30 holdings and small/mid-cap exposure are also important drawdown sources.

| Configuration | Input factors | Holdings | Annualized | Sharpe | Max drawdown | FF3 alpha (p) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main: linear ICIR + IVar | 4 | Top 100 | **11.24%** | **0.543** | **-26.43%** | -0.10% (0.967) |
| XGBoost raw + EW | 40 | Top 30 | 9.78% | 0.397 | -45.38% | +7.09% (0.107) |
| XGBoost raw + IVar | 40 | Top 30 | 11.61% | 0.486 | -39.13% | +7.90% (0.110) |

These configurations differ in holdings and factor constraints and are not fully matched comparisons. IVar only down-weights high-variance stocks after XGBoost selects the list; it does not change the selected names. Positive XGBoost alpha remains insignificant at the 5% level.

![Top 30 appendix candidates and benchmarks](results/final/nav_compare_en.png)

**Why did the legacy Chinese figure say “Linear N=5 / N=10,” while the English figure uses “Linear K=5 / K=10”?** This is a historical Top 30 comparison created before the final main strategy was selected. Five and ten are the factor counts of two earlier linear controls, not current main-strategy parameters. The English figure only corrects the label prefix to follow the convention that **K denotes factor count and N denotes holdings count**; the underlying backtests are unchanged. The current main strategy remains K=4 and Top 100. Adding K=4 to this historical comparison would require a new matched Top 30 backtest; the five-factor curve cannot simply be relabelled as four.

NAV and drawdown for the four XGBoost Top 30 stock weightings are now included in the right column of the [combined main-strategy/appendix figure](results/main_strategy/main_vs_xgb_top30_en.png) above and are not repeated here. The standalone appendix chart remains at `results/xgb_riskweight/riskweight_compare.png`.

### Historical Experiment Index

The legacy 38-factor Top 10 baseline, S7 rolling portfolio, WorldQuant-only Top 30, 40-factor-pool Top 50, market-neutral test, seven-sins audit and drawdown audit remain in the evolution chapters of [`docs/strategy.md`](docs/strategy.md). They document the research process and are no longer mixed with the current K=4, IVar, Top 100 results.

Reproduce the main strategy and appendix with:

```bash
python baseline/main_strategy_a.py
python baseline/attribution_main.py
python baseline/capacity_analysis.py

# Appendix: 40-factor XGBoost, not the main strategy
python baseline/xgb_strategy.py
python baseline/xgb_riskweight.py

# Build the combined figure from saved monthly returns without rerunning backtests
python baseline/plot_main_xgb_compare.py
```

## 2026 Pure Out-of-Sample Test (Pre-registered)

> This section follows **rules first, results after**: the rules below are committed to the repository before the 2026 data is downloaded, so the commit timestamp proves the configuration was fixed in advance. The test then runs the frozen configuration once, with no parameter changes, and every result — good or bad — is reported back here.

### Why this section exists

2020–2025 is a validation period, not out-of-sample: K, TopN and several penalty parameters were chosen by comparing results on that window, and the initial 40-factor screen used full-sample IC. The 2026 data was obtained only after all selection decisions were complete, so it is the only data never used for tuning.

### Frozen rules (not modified after this commit)

| Item | Value |
| --- | --- |
| Factor set | Four fixed factors: `a101_040`, `a101_088`, `alpha_097`, `a158_cord20` |
| Factor composition | ICIR weights; negative-IC factors sign-reversed before compositing |
| Stock weights | IVar inverse-variance weights, normalized within Top 100 |
| Holdings | Top 100 |
| Rebalancing | Month-end |
| Transaction cost | 0.002 one-way |
| Direction | Long only |
| Universe | Excludes ST and suspended names, listings younger than 120 trading days, and stocks with 60-day ADV below the cross-sectional 20th percentile |
| Factor pipeline | MAD winsorization → industry demeaning → Z-score |
| Training window | Fixed five years (2015–2019); no rolling reselection |

### Pre-declared metrics

After the test window ends, the following are reported with no post-hoc additions or removals:

1. Cumulative and annualized return;
2. Annualized volatility and Sharpe ratio;
3. Maximum drawdown;
4. Excess return vs CSI 300 and CSI 500;
5. FF3 annualized alpha and p-value;
6. Annualized one-way turnover.

### Results (backfilled 2026-12-01)

Test window: entry 2026-01-30 → 2026-11-30, 10 months (the 2026 year-end rebalance falls after the data cut-off, so December is excluded).

| Metric | 2026 pure out-of-sample | 2020–2025 validation (reference) |
| --- | --- | --- |
| Cumulative return | **−11.23%** | +89.46% |
| Annualized return | **−13.32%** | +11.24% |
| Annualized volatility | 20.47% | — |
| Sharpe ratio | **−0.601** | 0.543 |
| Maximum drawdown | **−19.07%** (within the <40% target) | −26.43% |
| Excess vs CSI 300 | **+1.35pp** (index −12.58%) | +8.75% |
| Excess vs CSI 500 | **+10.25pp** (index −21.48%) | +5.54% |
| FF3 annualized alpha | **+5.12%, p=0.368 (not significant)** | −0.10%, p=0.967 |
| FF3 loadings | MKT 1.46 / SMB 0.48 / HML 0.63, R²=0.960 | — |
| Annualized one-way turnover | 10.81× | 10.68× |

**Conclusion (preliminary, not final evidence on strategy efficacy):**

1. **The absolute return is negative.** Cumulative −11.23%, annualized −13.32%; the 15% annualized target is missed, and the result is far below the validation period.
2. **Relative return is positive but very small.** CSI 300 returned −12.58% and CSI 500 −21.48% over the same window, so the strategy lost 1.35 / 10.25 percentage points less. With only 10 months and 11 observations, this excess lies inside the noise band and is not evidence of stock-selection skill.
3. **FF3 alpha is positive but insignificant** (+5.12%, p=0.368). Loadings of MKT 1.46, SMB 0.48 and HML 0.63 with R²=0.960 mean returns are still explained mainly by market, size and value style — consistent with the validation-period finding of a style β+ portfolio without significant alpha.
4. **The sample is extremely short.** Ten months cannot establish long-run efficacy and cannot overturn the 2020–2025 results; this section offers one observation uncontaminated by parameter tuning.

**Why 2026 was negative (same-window attribution):**

- **Broad market decline**: CSI 300 −12.58%, CSI 500 −21.48%, equal-weighted all-A-share −16.21%; CSI 300 fell in 4 of 10 months and the equal-weighted market in 6 of 10.
- **Individual stocks fell far more than the index**: the sum of monthly cross-sectional median returns is about −34.7%. The index fell less only because mega-cap weights held up. This is a "mega-caps hold the index, small caps sell off" structure.
- **Small-cap headwind**: SMB returned −7.29% over the year and small caps beat large caps in only 4 of 11 months. The strategy's small-cap exposure (SMB loading 0.48) took a direct hit.
- **Value tailwind**: HML returned +11.09% and value beat growth decisively. The strategy's value loading (0.63) offset part of the loss: in 2026-07 and 2026-10 value returned +32.1% / +15.8% while the strategy returned +6.22% / −3.84%, versus CSI 500 at −17.02% / −15.72%.
- Overall, the loss came mainly from a broad sell-off compounded by a small-cap headwind. Value exposure and diversification reduced the damage but not enough to turn the return positive.

Monthly returns and style factors (returns are realised at month end, net of the 0.002 one-way cost):

| Month | Strategy | CSI 300 | CSI 500 | Excess vs CSI 300 | SMB | HML |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-02 | +1.44% | +0.09% | +3.44% | +1.35pp | +3.13% | −1.57% |
| 2026-03 | −9.55% | −5.53% | −12.02% | −4.02pp | −4.15% | +6.82% |
| 2026-04 | +3.58% | +8.03% | +9.61% | −4.45pp | −1.27% | −9.35% |
| 2026-05 | −5.19% | +1.76% | +0.12% | −6.96pp | −2.73% | −8.92% |
| 2026-06 | −8.89% | +1.78% | +8.04% | −10.67pp | −7.03% | −14.11% |
| 2026-07 | +6.22% | −7.86% | −17.02% | +14.07pp | −2.68% | +32.06% |
| 2026-08 | +7.53% | +0.80% | +6.11% | +6.73pp | +7.14% | −6.34% |
| 2026-09 | −1.58% | −5.78% | −6.50% | +4.20pp | +3.52% | +6.00% |
| 2026-10 | −3.84% | −8.54% | −15.72% | +4.70pp | −4.00% | +15.75% |
| 2026-11 | +0.04% | +3.23% | +4.89% | −3.19pp | −2.58% | −6.58% |
| **Cumulative** | **−11.23%** | **−12.58%** | **−21.48%** | **+1.35pp** | **−7.29%** | **+11.09%** |

Three readings stand out. First, three of the five outperforming months (07, 09, 10) coincide with strongly positive HML, while four of the six HML-negative months (04, 05, 06, 11) underperform — relative performance is driven mainly by the value style rather than stock selection. Second, value returned +32.1% / +15.8% in 07 and 10, and the strategy beat the CSI 300 by 14.1pp / 4.7pp and the CSI 500 by 23.2pp / 11.9pp in those months. Third, when HML fell 14.1% in June the strategy lost 8.89%, its worst month of the year.

**Data caveat:** 2026 `total_mv` is extrapolated using the 2025-12-31 share count and is used only for the FF3 attribution in this section, never for stock selection; `circ_mv` is derived as turnover value / turnover rate, with a 0.9995 correlation to the archived series and roughly 0.7% systematic bias. Stock selection uses a float market cap computed inside the strategy (`vol / turnover × close`) and does not depend on either approximation.

## Project Structure

```
.
├── baseline/                     Strategy, optimizer and audit scripts
│   ├── main_strategy_a.py        Current K=4 + IVar Top 100 strategy
│   ├── attribution_main.py       Return attribution from actual holdings
│   ├── capacity_analysis.py      Fees, market impact and capacity
│   ├── xgb_strategy.py           40-factor XGBoost appendix
│   ├── xgb_riskweight.py         XGBoost stock-level risk weights
│   ├── plot_main_xgb_compare.py  Combined main-strategy/XGBoost figure
│   ├── factor_lib/               Vectorized implementations of 470 candidates
│   └── ...                       Baseline, rolling and historical controls
├── data/                         Market data (not versioned)
│   └── raw/                      One long-table CSV per stock
├── data_io/                      Wide-table readers
├── docs/
│   ├── strategy.md               Full Chinese strategy document
│   └── strategy.en.md            English strategy document
├── results/
│   ├── main_strategy/            Main metrics, IC, NAV, sensitivity and holdings
│   ├── attribution_main/         Main factor contributions and exposures
│   ├── capacity/                 Capacity estimates
│   ├── final/                    Top 30 appendix candidate comparison
│   ├── xgb_strategy/             XGBoost predictions and performance
│   ├── xgb_riskweight/           XGBoost risk weights and holdings
│   └── ...                       Historical experiments and audits
├── scripts/                      Data download and wide-table conversion
└── utils/                        Factor tests, stock selection and NAV calculation
```

## Quick Start

Python 3.9+ is required.

```bash
pip install -r requirements.txt
```

### 1. Download Data

The repo ships a split data archive `data_archive/data.zip.001`–`.005` (about 416 MB total, split because of GitHub's 100 MB per-file limit). To restore it, put the five parts in one directory and run

```bat
copy /b data.zip.001 + data.zip.002 + data.zip.003 + data.zip.004 + data.zip.005 data.zip
```

Then unzip `data.zip` into `data/`. You can also skip the archive and re-download the data with the scripts below.

First fetch auxiliary data (CSI 300, trading calendar, industry classification, IPO/delisting dates), about one minute:

```bash
python scripts/03_download_index_aux.py
```

Then download market-wide daily bars, adjustment factors, and quarterly share counts. Two processes by default. Baostock temporarily bans frequent requests; the scripts include a circuit breaker that exits on a ban and skips files already downloaded:

```bash
python scripts/01_download_a_share.py
```

If bans are frequent, run the auto-resume daemon, which waits out the ban and continues without supervision:

```bash
python scripts/00_auto_resume_download.py
```

To download a single market only:

```bash
python scripts/01a_download_sh.py    # Shanghai
python scripts/01b_download_sz.py    # Shenzhen
```

### 2. Convert to Wide Tables

```bash
python scripts/02_pivot_to_wide.py
```

This writes wide tables such as `close_sh.csv` and `adj_factor_sz.csv`, plus derived `adj_close_*.csv`, `total_mv_*.csv`, and `circ_mv_*.csv`.

### 3. Run the Current Main Strategy

```bash
python baseline/main_strategy_a.py
python baseline/attribution_main.py
python baseline/capacity_analysis.py
```

Main metrics, charts and monthly holdings are written to `results/main_strategy/`; attribution and capacity outputs go to `results/attribution_main/` and `results/capacity/`. The legacy 38-factor baseline can still be reproduced with `python baseline/price_volume_baseline.py`, but it is not the current main strategy.

## Data Notes

Market data is large and is not committed, so re-download it as described above. Baostock limits both request rate and cumulative request count; around four processes trigger the blacklist (error code `10001011`). Bans usually last from one to twelve hours, and switching networks changes the outbound IP. The scripts default to two processes with a circuit breaker and resume automatically on rerun.

Fields in each per-stock long table:

```
date, code, open, high, low, close, preclose, volume, amount,
turn, tradestatus, pctChg, isST, peTTM, pbMRQ,
backAdjustFactor, totalShare, liqaShare
```

## Strategy Highlights

The full design is available in [English](docs/strategy.en.md) and [Chinese](docs/strategy.md).

- One back-adjusted price series end to end, so factors, returns and NAV share the same basis;
- The daily tradable universe excludes ST and suspended stocks, listings younger than 120 trading days, and stocks whose 60-day ADV is below the cross-sectional 20th percentile; liquidity screening occurs before factor tests;
- All 470 candidates use the same MAD winsorization, industry demeaning and Z-score pipeline; 40 pass the initial screen and four are fixed in the main strategy, with identical factor versions for testing and composition;
- Optimizer 1 combines |ICIR| gates, long-side tests, collinearity constraints and λ=0.3 shrinkage; the main strategy freezes its factors, while annual rolling reselection is only a control;
- Optimizer 2 implements all eight long-only allocation methods; the current strategy uses normalized IVar weights within Top 100;
- Rebalancing is monthly and the validation period is 2020–2025; turnover uses drifted weights, and the 0.002 one-way fee is deducted only at the NAV stage;
- Outputs include NAV, drawdown, IC, K/TopN sensitivity, FF3, actual-holdings attribution, capacity charts and monthly Excel holdings; no holdings-weight heatmap is generated.

## Known Limitations

1. CSI 300 and CSI 500 are price indices without dividend reinvestment, while back-adjusted stock returns include dividend effects; benchmark-relative returns must be interpreted with this mismatch in mind.
2. Baostock does not provide daily bars for delisted stocks; about 241 names delisted during 2015–2025 are missing, so the backtest has survivorship bias and returns are slightly optimistic.
3. Industry classification is a current snapshot only, so industry neutralization in early years is slightly biased.
4. Share counts are quarterly snapshots, so market cap cannot be computed exactly by day.
5. Baostock does not cover the Beijing Stock Exchange; "all A-shares" here means Shanghai + Shenzhen.
6. Limited capacity: the main strategy turns over 22.2x per year (one-way); under a square-root impact model, robust capacity is about RMB 100–300 million (see [docs/strategy.md section 11.5](docs/strategy.md)).
7. **The 2020–2025 results may be optimistic.** Many configurations were tried during the research — the 38-factor baseline, the S7 rolling portfolio, 40-factor XGBoost, several K and TopN values, and multiple penalty and fee assumptions — and all of those comparisons were made on 2020–2025. The initial screen also used full-sample IC. That window is therefore a validation period rather than a pure out-of-sample test, and it carries selection bias. The only untouched data is 2026 (see the [2026 pure out-of-sample test](#2026-pure-out-of-sample-test-pre-registered)).

## Progress

- [x] Shanghai/Shenzhen data download, back-adjusted wide tables, dynamic universe and liquidity filters
- [x] 470 candidates from four factor libraries, with 40 passing the IC/ICIR initial screen
- [x] Optimizer 1 gates, collinearity control and λ shrinkage; all eight Optimizer 2 weighting methods
- [x] Current main strategy: fixed K=4 + ICIR + IVar + Top 100, with monthly Excel holdings
- [x] Validation-period sensitivity tests for factor count K and holdings count TopN
- [x] Matched fixed-versus-rolling and CSI 300/CSI 500 comparisons
- [x] FF3 attribution and significance tests, identifying the strategy as a style-enhanced β+ portfolio
- [x] Four-factor contribution and exposure attribution from actual holdings
- [x] Fee sensitivity, market-impact and strategy-capacity analysis
- [x] Appendix for 40-factor XGBoost, raw/rank labels and stock-level risk weights
- [x] Seven-sins, drawdown and market-neutral audits; neutral version not adopted
- [x] 2026 pure out-of-sample test (run and backfilled: −11.23% cumulative, +1.35pp vs CSI 300, alpha insignificant)
- [ ] Xueqiu paper-trading tracking
