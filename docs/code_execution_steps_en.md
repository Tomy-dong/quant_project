# A-Share Multi-Factor Strategy: Complete Code Execution Steps from Data Download to Final Results

> Scope: the `a-share-multifactor-strategy/` directory. All commands in this document are assumed to be run from the **repository root**.
>
> The current final main strategy is: **470 candidate factors → pre-screened to 40 → Optimizer 1 selects K=4 once on 2015–2019 → factors and factor weights frozen on 2020–2025 → ICIR-shrinkage weighted composite → IVar stock weighting → Top100 → monthly backtest**.
>
> The repository also keeps research scripts for the 38-factor pool, Top10/Top30, S7, GMVP, the WorldQuant subset and XGBoost. They are **historical comparisons or an appendix**, not required steps of the current main strategy. This document lists all of them, but never presents old results as the current results.

---

## 0. Execution order at a glance

### 0.1 Full pipeline of the current main strategy

```text
Install dependencies
  ↓
03 Download index, trade calendar, industry, stock basic info
  ↓
01 Download SH/SZ A-share long tables (use 00 auto-resume when rate-limited)
  ↓
02 Pivot long tables to wide tables, derive adjusted prices and market caps
  ↓
Check whether data/benchmark.csv (CSI 500) exists
  ↓
factor_screen.py: compute four factor libraries → RankIC pre-screen 470 factors → 40 factors
  ├─ Optional: run Top30 equal-weight single-factor backtest for each of the 40 passed factors
  ↓
Prepare results/ff3/ff3_factors.csv
  ├─ Cache already exists: use it directly
  └─ No cache: rolling_top_weighted → optimizer1_heuristic → optimizer2_weights
                → ff3_regression
  ↓
main_strategy_a.py: in one run complete K sweep, TopN sweep, fixed/rolling comparison,
                    dual-benchmark comparison, FF3 regression, IC plots and main holdings export
  ↓
attribution_main.py: four-factor return attribution of the main strategy
  ↓
capacity_analysis.py: transaction cost and strategy capacity of the main strategy
  ↓
Optional appendix: xgb_strategy → xgb_riskweight → plot_main_xgb_compare
```

### 0.2 Shortest main path when data and caches already exist

First confirm the following files already exist:

- `data/close_sh.csv`, `data/close_sz.csv` and the other market wide tables;
- `data/csi300_daily.csv`;
- `data/benchmark.csv`, i.e. the CSI 500 series;
- `data/stk_company_info.csv`, `data/sse_stock_basic.csv`;
- `results/factor_pool/alpha191.npz`, `alpha158.npz`, `alpha101.npz`, `tsinghua.npz`, `meta.npz`;
- `results/factor_screen/screen_pass.csv`;
- `results/ff3/ff3_factors.csv`.

Then just run:

```powershell
python baseline/main_strategy_a.py
python baseline/attribution_main.py
python baseline/capacity_analysis.py
```

These three generate the main backtest and all main comparisons, the main-strategy return attribution, and the main-strategy capacity analysis, respectively. XGBoost and old experiments need not be run.

---

## 1. Environment and dependencies

### Step 1.1: Enter the repo and install base dependencies

```powershell
cd "d:\桌面所有文件\大四上课程\量化交易技术与实践\a-share-multifactor-strategy"
python -m pip install -r requirements.txt
```

**Relevant file:**

- `requirements.txt`: Baostock, pandas, NumPy, SciPy, Matplotlib, tqdm.

The main strategy also imports `statsmodels`, and the holdings Excel requires an Excel engine, so it is recommended to add:

```powershell
python -m pip install statsmodels openpyxl
```

Only needed when running the following optional content:

```powershell
python -m pip install xgboost pillow
```

- `xgboost`: the XGBoost appendix, and the legacy `final_pipeline.py` which imports XGBoost;
- `pillow`: legacy report scripts that generate a weight GIF.

### Step 1.2: Understand the unified backtest conventions

| Item | Current main-strategy setting | Main code location |
| --- | --- | --- |
| Market data range | 2015-01-01 ~ 2025-12-31 | `baseline/price_volume_baseline.py` |
| Factor-selection training window | 2015–2019, selected once in the fixed scheme | `baseline/main_strategy_a.py`, `baseline/optimizer1_heuristic.py` |
| Out-of-sample range | 2020–2025 | `baseline/rolling_multifactor.py`, `baseline/main_strategy_a.py` |
| Rebalancing | Last trading day of each month | `baseline/factor_lib/matrices.py` |
| Return alignment | Month-end signal held into the next month, `w[i-1] × r[i]` | `utils/utils.py` |
| Direction | Long-only, fully invested | `baseline/optimizer2_weights.py` |
| Transaction cost | 0.002 one-way, charged on post-drift turnover | `utils/utils.py` |
| Benchmarks | CSI 300 and CSI 500 | `data_io/io_framework.py` |
| Final holdings | Top100, IVar weighting | `baseline/main_strategy_a.py` |

---

## 2. From raw data: download and wide-table construction

### Step 2.1: Download auxiliary data first

```powershell
python scripts/03_download_index_aux.py
```

**Relevant code:**

- Entry point: `scripts/03_download_index_aux.py`;
- Unified downstream loading entry: `data_io/io_framework.py`, `data_io/__init__.py`.

**Download range:** 2015-01-01 ~ 2025-12-31.

**Outputs:**

| Output file | Content | Downstream use |
| --- | --- | --- |
| `data/csi300_daily.csv` | CSI 300 daily | Benchmark; some Alpha191/Tsinghua factors |
| `data/trade_calendar.csv` | Trade calendar | Date checks and incremental updates |
| `data/stk_company_info.csv` | Industry classification snapshot | Industry neutralization |
| `data/sse_stock_basic.csv` | Stock codes, listing date, delisting date, etc. | Build the download list; drop IPO stocks |

**Why run 03 first:** when 01 downloads individual stocks it preferentially reuses the stock list in `sse_stock_basic.csv` and reads listing/delisting dates to reduce invalid share-capital queries.

### Important: 03 does NOT download the full-history CSI 500 file

`data_io.load_benchmark(index="csi500")` actually reads `data/benchmark.csv`. In the current repository:

- `03_download_index_aux.py` only downloads CSI 300;
- `05_append_wide.py` appends 2026 CSI 500 data to `benchmark.csv`, but it is **not a full-history from-scratch downloader**;
- therefore, when preparing data from scratch, you must keep the bundled `data/benchmark.csv`, or separately prepare a same-format file covering 2015–2025 using Baostock's `sh.000905`.

Missing it will break the main strategy's dual-benchmark comparison, the FF3 script and the XGBoost appendix.

### Step 2.2: Download SH/SZ A-share individual-stock long tables

Normally run the all-market entry directly:

```powershell
python scripts/01_download_a_share.py 2 0.5
```

The arguments are, in order, "number of processes, extra pause seconds per stock". It is also fine to run with no arguments:

```powershell
python scripts/01_download_a_share.py
```

Default is 2 processes, 0 extra pause seconds. Do not casually raise it to 4 processes — the source code explicitly records Baostock blacklist rate-limiting issues.

**Relevant code:**

- All-market entry: `scripts/01_download_a_share.py`;
- Shared download logic: `scripts/_baostock_common.py`;
- Optional per-market entries: `scripts/01a_download_sh.py`, `scripts/01b_download_sz.py`.

If you prefer to run the two markets separately, use the two commands below in place of 01 (do not run them in addition):

```powershell
python scripts/01a_download_sh.py 2 0.5
python scripts/01b_download_sz.py 2 0.5
```

**Each stock actually downloads and merges three categories of data:**

1. Unadjusted daily OHLCV, turnover amount, turnover rate, trade status, pct change, ST flag, PE, PB;
2. Back-adjustment factor `backAdjustFactor`;
3. Four quarterly snapshots of `totalShare` and `liqaShare`.

**Output:** `data/raw/{code}.csv`, one long table per stock, 18 fields total:

```text
date, code, open, high, low, close, preclose, volume, amount,
turn, tradestatus, pctChg, isST, peTTM, pbMRQ,
backAdjustFactor, totalShare, liqaShare
```

**Resume / skip:** if the file already exists and contains `backAdjustFactor` and `totalShare`, it is skipped by default (`OVERWRITE=False`). If the file has incomplete fields, it is re-downloaded to fill them.

### Auto-resume when rate-limited

Use 00 instead of manually restarting 01 repeatedly:

```powershell
python scripts/00_auto_resume_download.py
```

**Relevant code:** `scripts/00_auto_resume_download.py`.

It probes the rate-limit status every 15 minutes and calls 01 once lifted; it reads `data/_download_last_run.log` until it sees "下载完成" (download complete), for up to 200 rounds. 00 is a guardian wrapper, not another data format, and not an extra step that must run after 01.

### Step 2.3: Pivot long tables to wide tables

```powershell
python scripts/02_pivot_to_wide.py
```

**Relevant code:**

- All-market entry: `scripts/02_pivot_to_wide.py`;
- Shared pivot logic: `scripts/_pivot_common.py`;
- Optional per-market entries: `scripts/02a_pivot_sh.py`, `scripts/02b_pivot_sz.py`.

You can also run per-market; together they replace 02:

```powershell
python scripts/02a_pivot_sh.py
python scripts/02b_pivot_sz.py
```

**Before:** `data/raw/*.csv` are long tables — one file per stock, one row per trading day.

**After:** `data/{field}_{sh|sz}.csv` are wide tables — rows = dates, columns = stock codes. Codes are converted from `sh.600000` to `600000.SH`.

Each market produces the following field prefixes:

| Type | Field prefix |
| --- | --- |
| Raw market data | `open`, `high`, `low`, `close`, `vol`, `amount` |
| Trading & valuation | `turnover_rate`, `pctChg`, `is_st`, `pe_ttm`, `pb` |
| Adjustment | `adj_factor`, `adj_close` |
| Market cap | `total_mv`, `circ_mv` |

Derived relationships:

```text
adj_close = close × backAdjustFactor
total_mv  = unadjusted close × totalShare
circ_mv   = unadjusted close × liqaShare
```

### Step 2.4: Data-convention check before factor computation

**Relevant code:** `baseline/factor_lib/matrices.py`.

This step is called automatically by `factor_screen.py` later; it does not need to be run separately. It performs:

1. Merge SH and SZ wide tables;
2. Multiply `open/high/low/close` uniformly by `adj_factor` to get back-adjusted prices;
3. Divide volume by the adjustment factor so that `vwap = amount/volume` is on the same scale as adjusted prices;
4. Keep `amount`, `turnover_rate`, `total_mv`, `is_st` in their original convention;
5. Do not blindly fill suspended-missing values with 0;
6. Take the last trading day of each month to form the month-end date sequence.

**Intermediate comparisons to verify here:**

- Unadjusted `close` is used for raw data and market cap; back-adjusted prices are used for factors and returns — the two must never be cross-used;
- The difference between `close` and `adj_close` should come from the adjustment factor;
- After merging, the SH/SZ dates and stock columns should have no duplicates;
- `close/open/high/low/vol/amount/adj_factor/turnover_rate/is_st` required by the main backtest must exist; FF3 additionally needs `pb` and `total_mv`.

---

## 3. Compute 470 candidate factors and pre-screen to 40

### Step 3.1: Compute the four factor libraries, resample to monthly, and RankIC pre-screen

```powershell
python baseline/factor_screen.py
```

**Main entry:** `baseline/factor_screen.py`.

**It executes internally in this order:**

1. `factor_lib/matrices.py` builds daily matrices and month-end dates;
2. `factor_lib/runner.py` computes each factor, immediately takes the month-end cross-section, and writes float32 to NPZ, avoiding keeping ~470 large daily matrices in memory at once;
3. `factor_screen.build_monthly()` constructs monthly returns and the tradable stock universe;
4. `utils/data_standardize.py` applies MAD winsorization → industry de-meaning → Z-score to each factor;
5. Computes monthly RankIC using the t-month-end factor vs t+1 monthly return;
6. Aggregates IC, ICIR and t-stat over the full sample (2015–2025) and the training sub-sample (2015–2019) separately;
7. Filters by full-sample rules: `|mean IC| ≥ 0.05`, `|ICIR| ≥ 0.5`, valid months `≥ 24`;
8. Computes the average cross-sectional correlation matrix among the passed factors.

**The four factor families and their code:**

| Library | Count | Computation code | Cached output |
| --- | ---: | --- | --- |
| Alpha191 | 189 | `baseline/factor_lib/alpha191pkg/alpha191_formulas.py`; low-level operators in `alpha_compute.py`, `alpha_formulas_utils.py` | `results/factor_pool/alpha191.npz` |
| Alpha158 | 158 | `baseline/factor_lib/alpha158.py` | `results/factor_pool/alpha158.npz` |
| Alpha101 | 101 | `baseline/factor_lib/alpha101.py` | `results/factor_pool/alpha101.npz` |
| Tsinghua 22 | 22 | `baseline/factor_lib/tsinghua.py` | `results/factor_pool/tsinghua.npz` |

Shared operators and cleaning are in `baseline/factor_lib/ops.py`; family loading/merging in `baseline/factor_lib/runner.py`; package entry is `baseline/factor_lib/__init__.py`.

**Pre-screen outputs:**

| Output | Meaning and intermediate comparison |
| --- | --- |
| `results/factor_pool/meta.npz` | Month-end dates and stock columns shared by all NPZs |
| `results/factor_screen/factor_summary.csv` | IC/ICIR/t/coverage of all candidates, plus a "passed" flag |
| `results/factor_screen/screen_pass.csv` | The 40 factors passing pre-screen and their composite signs |
| `results/factor_screen/family_digest.csv` | Candidate count, passed count, max |ICIR| comparison across the four families |
| `results/factor_screen/ic_panel.csv` | Monthly RankIC of every candidate factor |
| `results/factor_screen/ic_corr_matrix.csv` | Average cross-sectional correlation among passed factors |

**Check after running:** total candidates should be 470, and `screen_pass.csv` should contain 40; the sign of each passed factor is determined by the sign of its full-sample mean RankIC.

When NPZs already exist, the script reuses them by default. Only run the following when you truly want to recompute from the wide tables:

```powershell
python baseline/factor_screen.py --force
```

To recompute only specified families, use `--families`, e.g.:

```powershell
python baseline/factor_screen.py --families alpha101,alpha158 --force
```

Note: specifying families only recomputes those NPZs, but the final merge reads all families that already exist on disk; do not interpret this as deleting the other families.

### Step 3.2: Optional — single-factor Top30 comparison for each of the 40 passed factors

If step 3.1 has already generated `screen_pass.csv`:

```powershell
python baseline/factor_screen.py --backtest-only
```

Or do "pre-screen + single-factor backtest" in one command on the first run:

```powershell
python baseline/factor_screen.py --backtest
```

**Relevant code:** `single_factor_backtests()` in `baseline/factor_screen.py`; the backtest function reuses `baseline/price_volume_baseline.py`.

**Per-factor handling:** preprocess → align direction by mean-IC sign → select Top30 each month → equal weight → hold next month → charge 0.002 one-way cost.

**Outputs:**

- `results/single_factor/{factor}/`: performance, NAV and plots for each factor;
- `results/single_factor/summary.csv`: a unified comparison of the 40 single factors, sorted by Sharpe.

**The question this step answers:** before multi-factor composition, how does each passed factor perform when used directly for a long-only Top30 book — return, volatility, Sharpe, drawdown and turnover. It is not the final portfolio and does not replace Optimizer 1.

---

## 4. Prepare the FF3 factor file: the most commonly missed prerequisite of the main entry

`baseline/main_strategy_a.py` reads the following **before** it starts the K sweep:

```text
results/ff3/ff3_factors.csv
```

So there are two routes.

### Route A: FF3 cache already exists

As long as `results/ff3/ff3_factors.csv` exists, you do not need to rerun the rest of this section — go straight to section 5. `main_strategy_a.py` only reuses MKT, SMB, HML, RF from it for regression; it does not reconstruct FF3.

### Route B: no cache, rebuild from scratch

The current `ff3_regression.py` `main()` **not only constructs the three factors, but also forcibly reads three legacy strategy results**. So without modifying the code, run in this order:

```powershell
python baseline/rolling_top_weighted.py
python baseline/optimizer1_heuristic.py
python baseline/optimizer2_weights.py
python baseline/ff3_regression.py
```

Use a fresh terminal with no historical-experiment environment variables set, so the three scripts keep their default legacy input/output directories.

### Step 4.1: Generate the S7 rolling comparison

```powershell
python baseline/rolling_top_weighted.py
```

**Code:** `baseline/rolling_top_weighted.py`.

**What it does:** legacy 38-factor pool; train on the past 5 years each year; `|ICIR|` filter + long-leg excess annualized / long-leg t gate; weight by long-leg t; compares Top10, Top50, Top100.

**Key output:** `results/rolling_top/composite_factor.csv`, plus `factor_selection.csv` and per-TopN backtest directories.

### Step 4.2: Generate legacy Optimizer 1 results

```powershell
python baseline/optimizer1_heuristic.py
```

**Code:** `baseline/optimizer1_heuristic.py`.

**What it does:** default legacy 38 factors; training-window gates, add/remove/swap heuristic search, collinearity constraint, λ weight shrinkage; compares Top10/50/100 and compares λ=0.2/0.3/0.5 against long-leg-t weighting.

**Key outputs:**

- `results/optimizer1/factor_diagnostics.csv`;
- `results/optimizer1/factor_selection.csv`;
- `results/optimizer1/selection_summary.csv`;
- `results/optimizer1/composite_factor.csv`;
- `results/optimizer1/oos_performance.csv`, `sensitivity.csv`;
- FF3's next step forcibly requires `results/optimizer1/top100/holdings.csv`.

### Step 4.3: Generate legacy Optimizer 2 eight-method results

```powershell
python baseline/optimizer2_weights.py
```

**Code:** `baseline/optimizer2_weights.py`.

**Input:** `results/optimizer1/composite_factor.csv`.

**Comparison content:**

- Stock lists: Top10, Top50, Top100;
- Eight weighting methods: EW, IV, IVar, GMVP, ERC, RB, MDP, MDCP;
- Covariance: 36 months, shrinkage 0.2 toward diagonal, per-name cap 2/N;
- Additionally compares 24/36/60-month covariance windows for GMVP Top10.

**Key outputs:**

- `results/optimizer2/monthly_returns.csv.gz`;
- `results/optimizer2/comparison.csv`;
- `results/optimizer2/window_sensitivity.csv`, `window_annual.csv`;
- each `top{N}/{method}/holdings.csv`, performance and plots;
- FF3's next step forcibly requires `results/optimizer2/top10/GMVP/holdings.csv`.

### Step 4.4: Construct FF3 and run legacy strategy attribution comparison

```powershell
python baseline/ff3_regression.py
```

**Code:** `baseline/ff3_regression.py`.

**Three-factor construction:** within the tradable pool, a 2×3 double sort on size (2 groups) and B/M = 1/PB (3 groups); market-cap weighted; MKT minus an annualized 2% monthly risk-free rate; held into the next month.

**Also compares:** legacy Optimizer 2 GMVP Top10, legacy Optimizer 1 Top100, S7 Top100, CSI 300, CSI 500; regression uses Newey-West HAC with 3 lags.

**Output directory:** `results/ff3/`, including:

- `ff3_factors.csv`, `ff3_factor_stats.csv`;
- `strategy_monthly_returns.csv`, `ff3_regression.csv`;
- `ff3_factor_cum.png`, `ff3_alpha.png`, `ff3_loadings.png`, `ff3_main_fit.png`.

> The phrase "final main strategy GMVP Top10" in this script's docstring is a legacy-stage expression. The current main strategy is the fixed K=4, IVar, Top100 scheme in section 5.

---

## 5. Current final main strategy: one entry point completes all core comparisons

```powershell
python baseline/main_strategy_a.py
```

**Main entry:** `baseline/main_strategy_a.py`.

**Main dependencies:**

- Factor pool access: `baseline/factor_pool_source.py`;
- RankIC and composite: `baseline/rolling_multifactor.py`;
- Grouped long-leg diagnostics: `baseline/rolling_top_weighted.py`;
- Factor selection: `baseline/optimizer1_heuristic.py`;
- Stock weighting: `baseline/optimizer2_weights.py`;
- FF3 regression: `baseline/ff3_regression.py`;
- Preprocessing: `utils/data_standardize.py`;
- NAV, turnover and cost: `utils/utils.py`;
- Benchmark loading: `data_io/io_framework.py`.

Steps 5.1–5.5 below are all completed **internally, in sequence, by this one command**; do not rerun them separately.

### Step 5.1: Load the 40 factors and build training diagnostics

The code first calls `factor_pool_source.load_pool(mask_valid=True)`:

1. Read the four NPZs;
2. Keep only the 40 factors in `screen_pass.csv`;
3. Mask out non-tradable stocks with the same tradable-universe mask;
4. Apply MAD, industry neutralization, Z-score per factor;
5. Precompute RankIC, top/bottom group excess, long-short series, size exposure and monthly correlation matrices;
6. For each year in 2020–2025, build the "past 5 years" training diagnostics and average correlation matrix.

The tradable-universe conditions are: not ST, has volume and amount, listed for ≥120 trading days, and 60-day ADV above the 20th percentile of that month's cross-section.

Optimizer 1 gates are: training-window `|ICIR| ≥ 0.5`, long-leg annualized `> 0`, long-leg t `≥ 1`, long-short volatility no higher than the 70th percentile of the candidate pool, `|size β| ≤ 0.30`; pairwise correlation during search ≤ 0.7.

### Step 5.2: Compare factor count K, select K=4

Fix "select once on 2015–2019, freeze on 2020–2025", and also fix ICIR-shrinkage weights, IVar, Top100; vary only K:

```text
K = 4, 5, 6, 8, 10, 12, 15, 20
```

For each K it re-solves the factor set, builds the composite score, backtests and runs an FF3 regression, comparing:

- actual number of selected factors;
- cumulative / annualized return, annualized volatility, Sharpe, max drawdown;
- FF3 annualized alpha and p-value.

**Outputs:**

- `results/main_strategy/k_curve.csv`;
- `results/main_strategy/k_curve.png`, `k_curve_en.png`.

**Main-strategy choice:** K=4. At K=20 fewer than 20 factors pass the gates, so the actual count may be less than the nominal K — always check `K实际` (actual K), not just the horizontal-axis label.

### Step 5.3: Compare holdings count TopN, select Top100

Fix K=4, fixed factors, ICIR weights and IVar; vary only the number of holdings:

```text
TopN = 20, 30, 50, 100, 150, 200
```

Comparing cumulative / annualized return, volatility, Sharpe and max drawdown.

**Outputs:**

- `results/main_strategy/topn_curve.csv`;
- `results/main_strategy/topn_curve.png`, `topn_curve_en.png`.

**Main-strategy choice:** Top100. This step and 5.2 are separate single-variable sensitivity comparisons, not a full Cartesian product of all K×TopN.

### Step 5.4: Fixed factors vs rolling factors vs dual benchmarks vs FF3

The code constructs four monthly-return series:

1. **Fixed-factor main strategy:** uses only the 2015–2019 training result corresponding to 2020; the K=4 factors and weights are frozen over 2020–2025;
2. **Rolling comparison:** re-selects K=4 and re-estimates weights each year using the past 5 years;
3. **CSI 300:** `data/csi300_daily.csv`;
4. **CSI 500:** `data/benchmark.csv`.

The main strategy's final four factors:

```text
a101_040, a101_088, alpha_097, a158_cord20
```

At composition time, signs are first aligned by the training-period IC direction, then ICIR weights with λ=0.3 shrinkage toward equal weight; stocks are weighted by inverse variance of the past 36 months' returns within Top100. The backtest uses last-month weights times this-month returns, and charges 0.002 one-way cost on the post-drift turnover.

**Comparison metrics:** return, volatility, Sharpe, max drawdown, annualized excess over the two benchmarks; the fixed and rolling strategies additionally compare FF3 alpha, t, p, R² and 95% confidence interval.

**Outputs:**

| Output | Content |
| --- | --- |
| `results/main_strategy/final_compare.csv` | Final performance, excess and FF3 results for the four objects |
| `results/main_strategy/monthly_pnl.csv` | Monthly returns of the four objects; also used by later combined plots |
| `results/main_strategy/holdings_main.xlsx` | Monthly actual holdings and IVar weights of the main strategy |
| `results/main_strategy/nav_compare.png` | NAV of fixed, rolling and the two benchmarks |
| `results/main_strategy/drawdown.png` | Drawdown of the four objects |
| `results/main_strategy/nav_drawdown_main.png` | NAV–drawdown dual panel of only the main strategy and the two benchmarks |
| `results/main_strategy/ff3_alpha.png`, `ff3_alpha_en.png` | FF3 alpha and confidence interval for fixed and rolling |

**Anchors for verifying existing results:** main-strategy out-of-sample cumulative ≈ +89.46%, annualized ≈ 11.24%, Sharpe ≈ 0.543, max drawdown ≈ -26.43%; FF3 alpha ≈ -0.10%, p ≈ 0.967. Results may change if data, dependencies or code change; always defer to the freshly generated CSV.

### Step 5.5: Out-of-sample IC comparison of selected factors

At the end, the main entry reads the K=4 factor list and plots:

- monthly RankIC, mean line and ICIR of the four factors;
- a heatmap of mean RankIC by factor × year;
- single-period IC and cumulative IC for the top-3 factors by out-of-sample mean |IC|.

**Outputs:**

- `factor_ic_grid.png`, `factor_ic_grid_en.png`;
- `factor_ic_yearly_heatmap.png`, `factor_ic_yearly_heatmap_en.png`;
- `ic_panels_top3.png`.

These files are all under `results/main_strategy/`. This step compares factor predictive power, not another trading portfolio.

---

## 6. Post-main-strategy attribution and capacity analysis

### Step 6.1: Four-factor return attribution and time-varying exposure

```powershell
python baseline/attribution_main.py
```

**Code:** `baseline/attribution_main.py`.

**Prerequisite inputs:**

- `results/main_strategy/holdings_main.xlsx`;
- the four main-factor NPZs and `screen_pass.csv`;
- the same monthly returns and tradable universe.

**Process:** each month, run a cross-sectional regression of this-month individual returns on last-month-end standardized exposures of the four factors; compute the actual holdings-weighted exposure; decompose portfolio return into four factor contributions, an intercept and a residual; then compare exposure by year.

**Output directory:** `results/attribution_main/`:

- `attribution_monthly.csv`, `attribution_summary.csv`;
- `factor_contrib_bar.png`, `factor_contrib_bar_en.png`;
- `exposure_heatmap.png`, `exposure_heatmap_en.png`.

**Intermediate comparison:** which of the four factors contributes positively/negatively, whether contributions are significant, and whether exposures are stable across years. These are arithmetic sums of monthly contributions, not a direct compounding split of the NAV.

### Step 6.2: Transaction cost, market impact and strategy capacity

```powershell
python baseline/capacity_analysis.py
```

**Code:** `baseline/capacity_analysis.py`.

**Prerequisite inputs:** main-strategy holdings Excel, `data/amount_{sh|sz}.csv`, `close` and `adj_factor`.

**Process and comparison:**

1. Compute turnover from post-drift weight differences;
2. Compute 60-day ADV from turnover amount;
3. Sweep AUM: 1, 3, 5, 10, 20, 30, 50, 100 亿元 (100M RMB);
4. Sweep square-root impact parameter k = 5/10/20 bp;
5. Compare participation rate, 95th-percentile participation rate, fraction above 5%/10% participation, annualized impact cost, and net annualized return after impact.

**Output directory:** `results/capacity/`: `capacity.csv`, `capacity.png`, `capacity_en.png`.

---

## 7. Optional appendix: 40-factor XGBoost vs the main strategy

> XGBoost uses 40 factors and holds Top30; it is neither the current four-factor Top100 main strategy nor a single-variable ablation.

Run in order:

```powershell
python baseline/xgb_strategy.py
python baseline/xgb_riskweight.py
python baseline/plot_main_xgb_compare.py
```

### Step 7.1: Rolling-train XGBoost

**Code:** `baseline/xgb_strategy.py`.

- Features: the 40 pre-screened factors, direction-aligned by the pre-screen sign and standardized;
- Label: t-month-end features predict t+1 raw monthly return; currently `LABEL_MODE="raw"`;
- Training: retrained each year, rolling window of the past 5 years;
- Backtest: Top30 by predicted score, equal weight, 0.002 one-way cost;
- Comparison: CSI 300, CSI 500, FF3 alpha, and yearly feature importance saved.

**Output directory:** `results/xgb_strategy/`: `performance.csv`, `feature_importance.csv`, `nav_compare.png`, `composite_xgb.csv`.

### Step 7.2: Compare four stock-weighting methods on the same XGBoost score

**Code:** `baseline/xgb_riskweight.py`.

Fixes the XGBoost Top30 list and compares EW, IVar, GMVP, MDCP; computes performance and FF3 uniformly, and exports the holdings of the method with the highest annualized return among those meeting the drawdown condition.

**Output directory:** `results/xgb_riskweight/`: `summary.csv`, `pnl.csv`, `riskweight_compare.png`, and the best method's holdings CSV/XLSX plus a wide-table XLSX.

### Step 7.3: Combined plot of the main strategy and the XGBoost appendix

**Code:** `baseline/plot_main_xgb_compare.py`.

Reads (does not recompute) `main_strategy/monthly_pnl.csv` and `xgb_riskweight/pnl.csv`.

**Outputs:** `results/main_strategy/main_vs_xgb_top30.png` and `main_vs_xgb_top30_en.png`. Left side is the main strategy and the two benchmarks; right side is the four XGBoost weighting methods.

---

## 8. Historical research pipeline: run only when reproducing old comparisons

The following scripts all have a home, but **do not affect generation of the current main-strategy results**. It is recommended to run the environment-variable historical chains in a separate terminal, and not to reuse that terminal's variable configuration afterwards.

### 8.1 Legacy 38-factor static baseline and single-factor diagnostics

```powershell
python baseline/price_volume_baseline.py
python baseline/factor_longshort.py
python baseline/optimizer_factor_selection.py
```

| Order | Code | Comparison content | Main output |
| --- | --- | --- | --- |
| 1 | `baseline/price_volume_baseline.py` | 38-factor full-sample RankIC/ICIR, five-group split, selected-factor equal-weight composite, Top10 long-only baseline | `results/baseline/factor_summary.csv`, `composite_factor.csv`, performance and NAV |
| 2 | `baseline/factor_longshort.py` | Direction-aligned five-group long-short annualized return, Sharpe, t, win rate, drawdown for each legacy factor | `results/baseline/longshort.csv` |
| 3 | `baseline/optimizer_factor_selection.py` | S0–S7 filtering rules, ICIR / long-leg-t weighting and TopN sweep; an in-sample experiment | `results/optimizer/selection_compare.csv` etc. |

The third script depends on `factor_summary.csv` and `longshort.csv` produced by the first two; it cannot be run first.

### 8.2 Convention-fix 2×2 ablation and factor-overlap audit

Both can run independently, but both are based on the legacy 38 factors:

```powershell
python baseline/ablation_attribution.py
python baseline/factor_corr_audit.py
```

- `ablation_attribution.py`: capacity filter on/off × IC and composite convention unified/split, four groups in total; outputs `results/ablation/comparison.csv` and four-group details.
- `factor_corr_audit.py`: average Spearman correlation among the WorldQuant curated, Huatai and expanded price-volume factors; lists pairs with |corr| ≥ 0.7, clusters, and compares full-sample / training-period IC; outputs `results/rescreen/`.

### 8.3 Independently reproduce the old "new-factor-pool fixed/rolling + Optimizer 1/2" report

The current main entry already contains the final fixed/rolling comparison. Run the entire PowerShell chain below only when you need the old per-directory report:

```powershell
$env:FACTOR_SOURCE="factor_pool"
$env:RM_OUTPUT="rolling_pool"
$env:RM_TOP_N="30"
python baseline/rolling_multifactor.py

$env:FIXED_OUTPUT="fixed_pool"
python baseline/fixed_factor.py
python baseline/compare_rolling_fixed.py

$env:OPT1_OUTPUT="optimizer1_pool"
python baseline/optimizer1_heuristic.py

$env:OPT2_COMPOSITE="optimizer1_pool/composite_factor.csv"
$env:OPT2_OUTPUT="optimizer2_pool"
python baseline/optimizer2_weights.py
python baseline/strategy_vs_benchmark.py
```

**Correspondence:**

- `rolling_multifactor.py`: re-selects factors and ICIR weights each year, monthly stock changes within the year;
- `fixed_factor.py`: selects once on 2015–2019, frozen thereafter;
- `compare_rolling_fixed.py`: reads `rolling_pool` and `fixed_pool`, outputs aggregate performance, annual returns, NAV and a CSI 300 comparison to `results/rolling_vs_fixed/`;
- `optimizer1_heuristic.py`: generates `optimizer1_pool` on the 40-factor pool;
- `optimizer2_weights.py`: compares eight weight methods and TopN in `optimizer2_pool`;
- `strategy_vs_benchmark.py`: compares fixed Top30, rolling Top30, Optimizer 2 Top50 IVar/EW, dual benchmarks and FF3; outputs `results/benchmark_compare/`.

Note: `fixed_factor.py` defaults its factor source to `factor_pool`, while `rolling_multifactor.py` defaults to `legacy`. Without the explicit settings above, comparing them directly mixes in the "different factor source" variable.

### 8.4 Legacy Optimizer 2 process plots, legacy return attribution, market-neutral branch

First ensure the default legacy `optimizer1`, `optimizer2` and `rolling_top` results from section 4 have been generated, then run as needed:

```powershell
python baseline/report_extras.py
python baseline/return_attribution.py
python baseline/factor_ic_report.py
python baseline/market_neutral.py
```

| Code | Prerequisites and comparison | Output |
| --- | --- | --- |
| `baseline/report_extras.py` | Reads legacy Optimizer 2 GMVP/EW Top10 and the eight-method comparison; plots NAV/drawdown, number of names traded, weights, efficient frontier | `results/optimizer2/extras/` |
| `baseline/return_attribution.py` | Reads legacy `optimizer1/factor_selection.csv` and actual GMVP Top10 weights; decomposes monthly cross-sectional returns | `results/attribution/` |
| `baseline/factor_ic_report.py` | Reads the legacy Optimizer 1 yearly selection table; compares out-of-sample RankIC, Pearson IC, yearly IC and selection years | `results/factor_ic/` |
| `baseline/market_neutral.py` | Reads legacy GMVP Top10 holdings and monthly returns; 24-month rolling β; compares unhedged, CSI300/CSI500 hedged and 0/2/4/6/8% basis | `results/market_neutral/` |

None of these is the attribution script for the current `holdings_main.xlsx`; the current main-strategy attribution should use `attribution_main.py` from step 6.1.

### 8.5 Parameter search and compact-strategy experiments

These scripts all depend on the 40-factor pool and `results/ff3/ff3_factors.csv`; unless noted otherwise they can run independently:

| Code | Run command | Comparison matrix | Output dir |
| --- | --- | --- | --- |
| `baseline/final_pipeline.py` | `python baseline/final_pipeline.py` | Fixed/rolling × K=3/4/5/6/8/10; then EW/IVar × TopN=10/15/20/30/50/100, dual benchmarks and FF3 | `results/final_pipeline/` |
| `baseline/search_10pct.py` | `python baseline/search_10pct.py` | Fixed/rolling × K=4/5/10 × ICIR/longt × EW/IVar × Top30/50/100, 72 configs total | `results/search_10pct/` |
| `baseline/compact_strategy.py` | `python baseline/compact_strategy.py` | Fixed factors N=5/6/8/10 × ICIR/longt/EW factor weights, Top30 equal weight | `results/compact_strategy/` |
| `baseline/compact_topn.py` | `python baseline/compact_topn.py` | Fixed factors N=5/10 × EW/longt × TopN=10/15/20/30/50 | `results/compact_strategy/topn_sensitivity.*` |
| `baseline/factor_count_sensitivity.py` | `python baseline/factor_count_sensitivity.py` | Rolling K=3/4/5/6/8/10, Top30 equal weight; compares cross-year dedup factor count, dual-benchmark excess and FF3 | `results/factor_count_sensitivity/` |
| `baseline/final_report.py` | `python baseline/final_report.py` | Linear fixed N=5/10 EW, XGBoost EW, XGBoost+IVar, dual benchmarks and FF3 | `results/final/` |

For `final_report.py` to include the two XGBoost legs, `results/xgb_strategy/composite_xgb.csv` and `feature_importance.csv` must exist first; otherwise it can only skip the XGBoost part. The word "final" here is a historical name; the final main line remains `main_strategy_a.py`.

### 8.6 Seven-sins and drawdown audits: default is also the legacy WQ Top30 config

Both scripts read by default:

```text
results/optimizer1_wq03/composite_factor.csv
results/optimizer2_wq03_top30/top30/IVar/holdings.csv
```

If these results do not exist, generate them first with the legacy config below, then run the audits:

```powershell
$env:FACTOR_SOURCE="legacy"
$env:OPT1_POOL="wq"
$env:OPT1_ICIR_MIN="0.3"
$env:OPT1_OUTPUT="optimizer1_wq03"
python baseline/optimizer1_heuristic.py

$env:OPT2_COMPOSITE="optimizer1_wq03/composite_factor.csv"
$env:OPT2_OUTPUT="optimizer2_wq03_top30"
$env:OPT2_TOP_N="30"
python baseline/optimizer2_weights.py

python baseline/seven_sins_audit.py
python baseline/drawdown_audit.py
```

**Seven-sins script:** `baseline/seven_sins_audit.py`.

Compares survivorship bias, correct/lagged/lookahead signal, by-year returns, 0–0.8% one-way fees, multiple testing, extreme-month contribution, unachievable short returns, etc.; outputs `results/audit/`. Inputs can be changed via the `AUDIT_HOLDINGS` and `AUDIT_COMPOSITE` environment variables, but the default conclusions correspond to the legacy WQ config above.

**Drawdown script:** `baseline/drawdown_audit.py`.

Compares Sortino, CVaR95, longest underwater period; by default 40 random asset subsets with a rolling 36-month window, each comparing EW/IVar/GMVP; also looks at the 2020Q1, 2022 and 2024Q1 stress windows. Outputs `results/audit/drawdown/`. `DDA_GROUPS`, `DDA_WINDOW`, `DDA_ASSETS`, `DDA_TOP_N` only control the random-experiment parameters; they do not change the hard-coded legacy holdings paths.

---

## 9. Course-experiment baseline comparisons (early-project simple baselines)

> Location: `../课程实验/code/` (one directory above the main repo `a-share-multifactor-strategy/`).
>
> These are simple strategy baselines written early in the project under the course framework (`../课程实验/utils/`, `../课程实验/data_io/`), showing the evolution from single-factor timing and style exposure to multi-factor stock selection. They are **comparisons**, not prerequisites of the current main strategy — not running them does not affect reproduction of the main strategy.
>
> **Convention differences (important):** the course data is Shanghai-heavy, with Shenzhen filled in by `etl_sz.py`; the universe filter, transaction cost (the course momentum baseline uses 0.003 one-way vs 0.002 for the main strategy), factor pool and weighting method all differ from the main strategy. Therefore course-baseline results are only **directional comparisons** and cannot be compared horizontally with the main repo's `results/main_strategy/final_compare.csv`.
>
> Prerequisite to run: the required wide tables already exist under `../课程实验/data/` (`close_sh.csv`, `adj_factor_sh.csv`, etc., plus `benchmark.csv`). If Shenzhen data is missing, run `etl_sz.py` first (see 9.4); if data is missing overall, copy the main repo's `data/` wide tables into that directory, or generate them with the main repo's download pipeline and copy them over.

### 9.1 Momentum multi-factor baseline: `momentum_strategy.py`

The early baseline closest to the main-strategy framework; it supports running the Shanghai / Shenzhen / full-A universes separately.

**File:** `../课程实验/code/momentum_strategy.py`.

**Factor pool (19, all momentum/reversal, computed by `compute_momentum_factors()`):**

| Category | Factors |
| --- | --- |
| Huatai momentum (13) | `return_1/3/6/12m`, `wgt_return_1/3/6/12m`, `exp_wgt_return_3/6/12m`, `HAlpha` |
| Alpha101 (6) | `Alpha4`, `Alpha9`, `Alpha20`, `Alpha30`, `Alpha35`, `Alpha101` |

**Configuration (written as constants at the top of the script; switching market requires editing the source and rerunning):** `MARKET = "all"` (or `"sh"` / `"sz"`); range `2015-01-01 ~ 2025-12-31`; `TOP_N = 30`; `COMSN = 0.003`; `NUM_GROUP = 5`; factor-selection threshold `icir_threshold = 0.2`.

**Process:** load wide tables from `../课程实验/data/` → sample at month-end (back-adjusted price = `close × adj_factor`) → tradable-universe filter (not ST, has trades, amount ≥ 10,000) → compute the 19 factors → call `utils/FactorTest.factor_test` for IC / five-group / long-short tests → select by `|RankIC IR| ≥ 0.2` (if fewer than 3 pass, take the 3 with highest |ICIR|) → align by RankIC direction then equal-weight composite → Top30 equal weight, monthly rebalance, charge 0.003 one-way cost via `utils/utils.calc_nav` → output performance and NAV plot.

**Run:**

```powershell
cd "d:\桌面所有文件\大四上课程\量化交易技术与实践\课程实验\code"
python momentum_strategy.py
```

To switch market: change `MARKET` at the top to `"sh"` or `"sz"` and rerun; three runs yield three result sets. Shenzhen data starts from 2020; the script automatically aligns to the actual start date.

**Outputs:** under `../课程实验/output/momentum/{all,sh,sz}/` each contains:

- `factor_summary.csv`: mean, std, ICIR, p+ of RankIC / NormalIC / long-short monthly mean return for each factor;
- `composite_factor.csv`: monthly factor panel after equal-weight composition of selected factors;
- `performance.csv`: cumulative return, annualized return, annualized volatility, Sharpe, max drawdown, annualized turnover;
- `nav.png`: strategy NAV vs CSI 300 benchmark NAV.

**Comparison points with the main strategy:** this is the early prototype of the main strategy's "factor test → ICIR filter → direction align → composite → TopN selection" framework. Compared with the main strategy: the factor pool has only 19 momentum factors (main strategy 470 → 40 → 4), uses equal-weight composition (main strategy uses ICIR-shrinkage weights with λ=0.3), Top30 equal weight (main strategy Top100 + IVar), has no Optimizer 1 gates or collinearity constraint, 0.003 one-way cost, and the universe has no ADV-percentile filter or 120-day listing restriction. The main strategy was built up progressively on this baseline's framework.

### 9.2 Simple timing and style baselines: `lab01` / `lab02` / `lab03`

The three scripts correspond to course Parts I / II / III; run them in order; outputs all land in the `../课程实验/output/` root directory.

| Script | Baseline content | Main outputs | Comparison meaning |
| --- | --- | --- | --- |
| `code/lab01_ma20.py` | CSI 300 index MA20 / MA30 moving-average timing, signal lagged by one day to avoid lookahead | `part1_price_ma20.png`, `part1_price_ma30.png`, `part1_ma20_nav.png`, `part1_ma30_nav.png` | The simplest timing baseline: MA timing vs buy-and-hold |
| `code/lab02_return_smallcap.py` | Individual-stock return statistics + an equal-weight portfolio of the 100 smallest Shanghai market-cap stocks | `part2_return_hist.png`, `part2_small_cap_performance.csv`, `part2_small_cap_nav.png` | Return from pure market-cap style exposure; hints at the origin of the main strategy's small/mid-cap positioning |
| `code/lab03_beta_portfolio.py` | Mean-variance feasible set, rolling Beta, Beta-one portfolio | `part3_mean_variance.png`, `part3_feasible_set.png`, `part3_rolling_beta.png`, `part3_beta_one_weights.csv`, `part3_beta_one_portfolio.png`, `part3_beta_one_nav.png` | Concept validation of risk/return tradeoff and Beta neutralization; corresponds to the market-neutral branch the main strategy ultimately did not adopt |

```powershell
cd "d:\桌面所有文件\大四上课程\量化交易技术与实践\课程实验\code"
python lab01_ma20.py
python lab02_return_smallcap.py
python lab03_beta_portfolio.py
```

All three read from `../课程实验/data/`: `lab01` uses `csi300_daily.csv`; `lab02` / `lab03` use Shanghai wide tables and individual-stock long tables.

### 9.3 Factor-research and weighting-process baselines: `lab04` / `lab05` / `lab06`

| Script | Content | Output dir | Comparison meaning |
| --- | --- | --- | --- |
| `code/lab04_framework.py` | Offline mean-variance experiment: efficient frontier, tangency-portfolio weights, capital allocation line (CAL), rolling-window weights | `../课程实验/output/lab04/` (`frontier.csv/png`, `weights.csv`, `summary.csv`, `cal.csv/png`, `window_weights.csv/png`, `sample_info.csv`) | Theoretical baseline of capital-allocation optimization; the main repo's `optimizer2_weights.py` eight-method weighting is its engineering extension |
| `code/lab05_framework.py` | Run cell-by-cell with `# %%`: daily BP cross-sectional regression (L05-BP, L05-BP-MV) → score-based stock-selection portfolio (L05-00, outputs holdings/NAV/performance) → monthly regression and risk decomposition (L05-01~06) | `../课程实验/output/lab05/` (`score_holdings.csv`, `score_nav.csv`, `score_performance.csv`, `daily_bp_*`, `factor_returns.csv`, etc.) | Complete pipeline of single-factor cross-sectional regression and portfolio attribution; corresponds to the main repo's `return_attribution.py` / `attribution_main.py` |
| `code/lab05_practice2_example1.py` | Practice-2 example: BP + market-cap multi-factor modeling and factor-return interpretation | `../课程实验/output/lab05/practice2_example/` (`score_nav.png`, `monthly_factor_returns.png`, `portfolio_attribution.png`) | Classroom example of multi-factor regression attribution |
| `code/lab06_practice_example.py` | Classroom demo: factor preprocessing (winsorize / standardize / industry-neutralize), IC, five-group, long-short test | Nothing written to disk | Pure teaching demo; no need to rerun as a baseline |

**Run note:** the comments in both `lab04_framework.py` and `lab05_framework.py` state "run cell-by-cell by `# %%` in Spyder / run the whole file". In particular, the score-selection cell of `lab05_framework.py` contains `from data_loader import load_panel, DATA_DIR, OUTPUT_DIR`, but there is **no `data_loader.py` module under the current `../课程实验/code/` directory** — the files in `output/lab05/` were left over from a historical run. To rerun that cell from scratch, restore the `data_loader` module first, or change that cell to reference `../课程实验/data/` directly; otherwise running the whole file will raise `ModuleNotFoundError` there. `lab01`–`lab04` and `momentum_strategy.py` have no such problem and can be run directly with `python`.

### 9.4 Data-prep and deprecated scripts (not baselines; documented for completeness)

| Script | Role | Need to rerun for baselines? |
| --- | --- | --- |
| `code/etl_sz.py` | Shenzhen ETL: aggregates `sz.*.csv` from the external `data备份/raw/sse_daily_2/` into `close_sz` etc. wide tables, and reconstructs back-adjusted prices by compounding `pctChg` to back out `adj_factor`. **The input directory is hard-coded to** `d:\桌面所有文件\大四上课程\量化交易技术与实践\data备份\raw\sse_daily_2`. | Only when `../课程实验/data/` is missing Shenzhen wide tables; the main repo's `scripts/02` already produces equivalent outputs that can be copied over as a substitute |
| `code/lec01_download.py` | Course homework: download Shanghai A-share daily lines to `data/raw/sse_daily/` via Baostock | Only for course-homework reproduction; main-strategy download uses the main repo's `scripts/01` |
| `quant1.py` (in the `../课程实验/` root, not in `code/`) | A throwaway download-test script, content duplicated and incomplete | No need to run |
| `code/lab05_practice2_example(没用了).py` | The filename itself marks it "没用了" (deprecated); it is the obsolete old version of `lab05_practice2_example1.py` | Do not run |

---

## 10. Optional: update to 2026 and generate the latest holdings

> Do not run this section if you only want to reproduce the 2020–2025 final main results. `05_append_wide.py` modifies the existing wide tables, and `06_regen_factor_pool.py` rewrites the factor NPZs.

Strictly in order:

```powershell
python scripts/04_download_incremental.py 2 0.3
python scripts/05_append_wide.py
python scripts/06_regen_factor_pool.py
python scripts/07_gen_latest_holdings.py
```

| Order | Code | Input → Output | Notes |
| --- | --- | --- | --- |
| 1 | `scripts/04_download_incremental.py` | Existing wide-table stock columns + Baostock → `data/raw_incr/{code}.csv` | Extends existing stocks from 2026-01-01 to 2026-10-30; backfills history from 2015 for newly missing stocks; does not download new share capital; supports resume |
| 2 | `scripts/05_append_wide.py` | `raw_incr` + original wide tables → updated `data/*.csv` | New values overwrite old on the same date; derived market caps use old share capital forward-filled; appends CSI300/CSI500/calendar, refreshes industry and basic info |
| 3 | `scripts/06_regen_factor_pool.py` | Wide tables extended to 2026-10-30 → recompute the four NPZs | Only appends new rows to the month-end panel, preserving old historical values; does not regenerate `screen_pass.csv` |
| 4 | `scripts/07_gen_latest_holdings.py` | Fixed K=4 main logic + extended factor pool → 2026 holdings | First regression-validates the recomputed 2020–2025 holdings against `holdings_main.xlsx`, then outputs the new holdings |

**Seventh-step outputs:**

- `results/main_strategy/holdings_2026.xlsx`;
- `results/main_strategy/holdings_extended.xlsx`.

The latest signal date is 2026-10-30, corresponding to the next-month simulated holdings. It skips the K/TopN curves, plotting and FF3, and does not overwrite the original main-backtest results.

---

## 11. Full script coverage checklist (main-repo scripts; course-experiment baselines see section 9)

This is for reverse-checking "did any script go undocumented". Legend: **Main line** = required for or directly depended on by the current final backtest; **Conditional prerequisite** = run only when the corresponding cache is missing; **Optional** = diagnostics / appendix / update; **Historical** = old research comparison; **Module** = imported, not executed alone.

### 11.1 `scripts/` data entries and shared modules

| File | Category | Location & role in this doc |
| --- | --- | --- |
| `scripts/00_auto_resume_download.py` | Optional | 2.2; auto-resume 01 when rate-limited |
| `scripts/01_download_a_share.py` | Main line (from scratch) | 2.2; all-market long-table download |
| `scripts/01a_download_sh.py` | Alternative to 01 | 2.2; Shanghai only |
| `scripts/01b_download_sz.py` | Alternative to 01 | 2.2; Shenzhen only |
| `scripts/02_pivot_to_wide.py` | Main line (from scratch) | 2.3; all-market wide tables |
| `scripts/02a_pivot_sh.py` | Alternative to 02 | 2.3; Shanghai wide tables only |
| `scripts/02b_pivot_sz.py` | Alternative to 02 | 2.3; Shenzhen wide tables only |
| `scripts/03_download_index_aux.py` | Main line (from scratch) | 2.1; CSI300, calendar, industry, basic info |
| `scripts/04_download_incremental.py` | Optional | 10; 2026 incremental long tables |
| `scripts/05_append_wide.py` | Optional | 10; merge increment and update auxiliary data |
| `scripts/06_regen_factor_pool.py` | Optional | 10; extend the four factor NPZs |
| `scripts/07_gen_latest_holdings.py` | Optional | 10; generate 2026 holdings |
| `scripts/_baostock_common.py` | Module | 2.1–2.2; shared functions for download, retry, circuit-breaking, resume |
| `scripts/_pivot_common.py` | Module | 2.3; long-table reading, field mapping and derived wide tables |

### 11.2 `baseline/` top-level strategy and analysis scripts

| File | Category | Location & role in this doc |
| --- | --- | --- |
| `baseline/main_strategy_a.py` | **Main line** | 5; total entry for the current final main strategy and all core comparisons |
| `baseline/plot_monthly_returns_table.py` | Main-line post-analysis | After 5; monthly return table plus beta, up/down capture and offensive/defensive metrics against both benchmarks |
| `baseline/plot_nav_drawdown_annual.py` | Main-line post-analysis | After 5; combined NAV, drawdown, relative NAV and annual return/excess dashboard with its source CSV |
| `baseline/factor_screen.py` | **Main line** | 3; compute/load 470 factors, pre-screen, optional single-factor backtest |
| `baseline/factor_pool_source.py` | Main-line module | 5.1; feeds the 40 factors and tradable universe into the main strategy |
| `baseline/price_volume_baseline.py` | Main-line dep / historical entry | 1, 3, 8.1; shared constants, monthly resampling, universe, legacy 38 factors and backtest functions |
| `baseline/rolling_multifactor.py` | Main-line dep / historical entry | 5, 8.3; RankIC, composite, shared fixed/rolling logic |
| `baseline/rolling_top_weighted.py` | Main-line dep / conditional prerequisite | 4.1, 5, 8; grouped excess and the S7 legacy entry |
| `baseline/optimizer1_heuristic.py` | Main-line dep / conditional prerequisite | 4.2, 5, 8; gates, heuristic factor selection and λ shrinkage |
| `baseline/optimizer2_weights.py` | Main-line dep / conditional prerequisite | 4.3, 5, 8; IVar and eight-method weighting |
| `baseline/ff3_regression.py` | Main-line dep / conditional prerequisite | 4.4; FF3 construction and regression functions |
| `baseline/attribution_main.py` | Main-line post-analysis | 6.1; current main-strategy four-factor attribution |
| `baseline/capacity_analysis.py` | Main-line post-analysis | 6.2; current main-strategy capacity |
| `baseline/xgb_strategy.py` | Optional appendix | 7.1; 40-factor XGBoost |
| `baseline/xgb_riskweight.py` | Optional appendix | 7.2; XGBoost four-weight comparison |
| `baseline/plot_main_xgb_compare.py` | Optional appendix | 7.3; combined main-strategy vs XGB plot |
| `baseline/fixed_factor.py` | Historical | 8.3; standalone fixed-factor legacy report |
| `baseline/compare_rolling_fixed.py` | Historical | 8.3; standalone fixed/rolling directory comparison |
| `baseline/strategy_vs_benchmark.py` | Historical | 8.3; legacy-pool strategy, dual-benchmark and FF3 summary |
| `baseline/optimizer_factor_selection.py` | Historical | 8.1; S0–S7 rule experiment |
| `baseline/factor_longshort.py` | Historical | 8.1; legacy 38-factor long-short diagnostics |
| `baseline/factor_corr_audit.py` | Historical | 8.2; legacy factor-overlap audit |
| `baseline/ablation_attribution.py` | Historical | 8.2; capacity × convention 2×2 ablation |
| `baseline/report_extras.py` | Historical | 8.4; legacy Optimizer 2 process plots |
| `baseline/return_attribution.py` | Historical | 8.4; legacy GMVP Top10 return attribution |
| `baseline/factor_ic_report.py` | Historical | 8.4; legacy yearly factor IC report |
| `baseline/market_neutral.py` | Historical / not-adopted branch | 8.4; futures hedge and basis sensitivity |
| `baseline/final_pipeline.py` | Historical | 8.5; early unified grid experiment |
| `baseline/search_10pct.py` | Historical | 8.5; 72-config annualized-target search |
| `baseline/compact_strategy.py` | Historical | 8.5; compact fixed-factor and weight experiment |
| `baseline/compact_topn.py` | Historical | 8.5; compact-strategy TopN sensitivity |
| `baseline/factor_count_sensitivity.py` | Historical | 8.5; legacy rolling K sensitivity |
| `baseline/final_report.py` | Historical | 8.5; legacy linear/XGB final report |
| `baseline/seven_sins_audit.py` | Historical audit | 8.6; legacy WQ Top30 seven-sins audit |
| `baseline/drawdown_audit.py` | Historical audit | 8.6; legacy WQ Top30 random backtest and stress test |

### 11.3 Supporting library files: not run one by one, but imported by the main pipeline

| File / directory | Role |
| --- | --- |
| `data_io/io_framework.py` | Reads wide tables and csi300/csi500/csi200 benchmarks; its `__main__` is only an IO demo, not a strategy step |
| `data_io/__init__.py` | Exports `load_data`, `write_data`, `load_benchmark` |
| `utils/data_standardize.py` | MAD, industry neutralization, Z-score |
| `utils/FactorTest.py` | Legacy baseline IC, grouping and other single-factor tests |
| `utils/stockselection.py` | Generates a 0/1 weight matrix from TopN indices |
| `utils/utils.py` | NAV, returns, drift turnover, transaction cost and performance |
| `utils/report_plots.py` | Shared plotting functions for legacy Optimizer reports |
| `utils/__init__.py` | Utils package entry |
| `baseline/factor_lib/matrices.py` | Daily matrices, adjustment convention, vwap, month-end dates, benchmark matrices |
| `baseline/factor_lib/runner.py` | Per-family per-factor computation, month-end sampling, NPZ read/write |
| `baseline/factor_lib/ops.py` | Factor arithmetic and cleaning operators |
| `baseline/factor_lib/alpha101.py` | Full Alpha101 computation |
| `baseline/factor_lib/alpha158.py` | Alpha158 computation |
| `baseline/factor_lib/tsinghua.py` | Tsinghua 22-factor computation |
| `baseline/factor_lib/alpha191pkg/alpha191_formulas.py` | Alpha191 formula engine |
| `baseline/factor_lib/alpha191pkg/alpha_compute.py` | Alpha191 low-level computation |
| `baseline/factor_lib/alpha191pkg/alpha_formulas_utils.py` | Alpha191 formula helper functions |
| `baseline/factor_lib/__init__.py`, `baseline/factor_lib/alpha191pkg/__init__.py` | Package import entries |

---

## 12. Related code packages outside the repo and non-strategy steps

This document's body covers the `a-share-multifactor-strategy/` repository. There are a few other pieces of code in the workspace with different purposes; they are集中说明 here so they are not mistaken for part of the main pipeline.

### 12.1 `../期末报告/code/`: the final-report data code package (an alternative data-prep path)

This is a **standalone data code package** outside the main repo, responsible only for data download and wide-table conversion; it contains no factors, backtests or optimizers. It broadly corresponds to the main repo's `scripts/` 00/01/01a/01b/02/02a/02b/03, but adds two scripts the main repo does not have:

| File | Location | Purpose | Required for main pipeline? |
| --- | --- | --- | --- |
| `01c_fill_from_sse.py` | `../期末报告/code/01c_fill_from_sse.py` | Uses a classmate-provided `data/sse_daily/sse_daily/{code}.csv` (all-market 13-field OHLCV) as the market-data base, filling only the 5 missing fields: `peTTM/pbMRQ`, `backAdjustFactor`, `totalShare/liqaShare`. About twice as fast as downloading from scratch; time-trimmed to 2015-01-01–2025-12-31. Outputs are field-identical to `01_download_a_share.py` and can be mixed; supports resume. | No; only as a substitute for `01` when you have this classmate dataset and want to speed up the download |
| `04_course_reference_etl.py` | `../期末报告/code/04_course_reference_etl.py` | A backup reference of the course-experiment `etl_sz.py`. The README explicitly states "一般不用跑" (generally no need to run). | No; kept only as a comparison archive |

This package's three data routes (see [`../期末报告/code/README.md`](../../期末报告/code/README.md) for details):

- **Route A (classmate OHLCV available, recommended):** `03` → `01c_fill_from_sse.py` → `02`
- **Route B (full from-scratch reproduction):** `03` → `01_download_a_share.py` → `02`
- **Route C (hang-and-resume):** `00_auto_resume_download.py` → `02`

Whichever route, the final 18-field long tables in `data/raw/` are convention-identical to the main repo's `scripts/01` outputs, and everything downstream goes through the main repo's factor and backtest pipeline. Therefore `01_download_a_share.py` in this document's main pipeline can be replaced by Route A's `01c_fill_from_sse.py`, but after the replacement you still must return to the main repo to run `02` (or use that package's `02`, equivalently) and all subsequent steps.

### 12.2 `因子库/`, `quant-main/`: reference code, not strategy execution steps

| Directory | Content | Relationship to this document |
| --- | --- | --- |
| `../因子库/` | `alpha158_formulas.py`, `alpha191_formulas.py`, `WorldQuant_alpha101_code-master/` and other original factor-formula references | The formula source used when the main repo's `baseline/factor_lib/` reproduced Alpha158/191/101; not run on its own |
| `../quant-main/quant-main/` | Course framework: `lec01`–`lec03`, `lab01_review`, `lab04`–`lab06`, `utils/`, `data_io/` | Course teaching code; some main-repo tools (`utils/`, `data_io/`) evolved from it, but it is not an execution entry of the current strategy |

The baseline scripts in `../课程实验/code/` are covered in section 9; only the remaining pure-reference directories are explained here. These directories do not need to appear in the current main-strategy execution order; the main repo already contains all code actually needed to run the main strategy.

### 12.3 `生成PDF.bat`: document PDF generation (not a strategy step)

`生成PDF.bat` in the repository root calls `.trae/skills/md-latex-to-pdf/scripts/build_pdf.py` to render `docs/strategy.md` into `docs/strategy.pdf`. It is a **report-delivery action**, unrelated to strategy data, factors or backtests; running it does not change any strategy result and does not depend on backtest outputs under `results/`.

```powershell
生成PDF.bat
```

Requires Edge installed locally (for formula rendering). If Markdown is sufficient, this step is not needed.

---

## 13. Final verification order and common sequencing mistakes

### 13.1 Master command list to reproduce the current main strategy from scratch

```powershell
# 1) Environment and raw data
python -m pip install -r requirements.txt
python -m pip install statsmodels openpyxl
python scripts/03_download_index_aux.py
python scripts/01_download_a_share.py 2 0.5
python scripts/02_pivot_to_wide.py
# here confirm the bundled data/benchmark.csv exists and covers 2015–2025

# 2) 470 → 40; single-factor Top30 is an optional comparison
python baseline/factor_screen.py
python baseline/factor_screen.py --backtest-only

# 3) run the following four only when results/ff3/ff3_factors.csv is missing
python baseline/rolling_top_weighted.py
python baseline/optimizer1_heuristic.py
python baseline/optimizer2_weights.py
python baseline/ff3_regression.py

# 4) current main strategy and all core comparisons
python baseline/main_strategy_a.py

# 5) current main-strategy post-analysis
python baseline/attribution_main.py
python baseline/capacity_analysis.py
```

If the factor NPZs, the pre-screen table and FF3 all already exist, use the three shortest commands in section 0.2.

### 13.2 Verify in this order after running

1. `data/raw/` has the individual-stock long tables, and the SH/SZ wide tables and auxiliary files are complete;
2. `data/benchmark.csv` exists and is CSI 500 — do not mistake `csi500_daily.csv` for the read path;
3. `results/factor_pool/` has the four family NPZs and `meta.npz`;
4. `factor_summary.csv` covers 470 candidates, and `screen_pass.csv` has 40;
5. If you ran the single-factor comparison, `results/single_factor/summary.csv` exists;
6. `results/ff3/ff3_factors.csv` dates align with the main-backtest out-of-sample months;
7. Under `main_strategy`, the K curve, TopN curve, final comparison, monthly returns and main holdings are all generated;
8. `final_compare.csv` simultaneously contains fixed factors, rolling factors, CSI 300 and CSI 500;
9. The main holdings' four factors are `a101_040/a101_088/alpha_097/a158_cord20`, configured as IVar Top100;
10. The attribution and capacity scripts read `holdings_main.xlsx` — do not misuse the legacy GMVP Top10 holdings;
11. XGBoost writes only to the appendix directories and the combined plot; it does not overwrite the main strategy;
12. If doing the 2026 update, you must follow 04→05→06→07 — do not recompute factors before merging the wide tables.

### 13.3 Most common sequencing mistakes

- **Running only the main entry but missing FF3:** prepare `ff3_factors.csv` per section 4 first.
- **Running `ff3_regression.py` directly to rebuild FF3:** first generate the three legacy strategy inputs it forcibly reads.
- **Assuming dual benchmarks are complete after running 03:** you still need to check `data/benchmark.csv`.
- **Running 01 and 01a/01b all together:** the per-market entries are alternatives, not additional required steps.
- **Running the main backtest right after changing data:** if the wide tables changed, recompute the factor NPZs first and re-check the pre-screen table; only `--force` forces recomputation of existing families.
- **Treating the full-sample pre-screen as pure out-of-sample factor selection:** 470→40 uses full-sample thresholds, and the fixed/rolling optimizers then use their respective training windows; this convention cannot be omitted when interpreting results.
- **Treating the legacy `final_pipeline.py` / `final_report.py` as the final entry:** the current final main entry is `baseline/main_strategy_a.py`.
- **Applying legacy Top10/Top30 audit conclusions directly to the current Top100:** the legacy audit scripts have hard-coded legacy paths; current results should be judged by the main-strategy outputs, the main attribution and the capacity analysis.
