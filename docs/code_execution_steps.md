# A 股多因子策略：从数据下载到最终结果的完整代码执行步骤

> 适用目录：`a-share-multifactor-strategy/`。本文所有命令都默认在**仓库根目录**执行。
>
> 当前最终主策略是：**470 个候选因子 → 初筛 40 个 → 2015–2019 年用优化器一固定选择 K=4 → 2020–2025 冻结因子与因子权重 → ICIR 收缩权重合成 → IVar 个股配权 → Top100 → 月频回测**。
>
> 仓库里还保留了 38 因子、Top10/Top30、S7、GMVP、WorldQuant 子集和 XGBoost 等研究脚本。它们是**历史对照或附录**，不是当前主策略的必跑步骤。本文会把它们全部列出，但不会把旧结果误写成当前结果。

---

## 0. 先看执行顺序

### 0.1 当前主策略完整链路

```text
安装依赖
  ↓
03 下载指数、交易日历、行业、股票基本资料
  ↓
01 下载沪深 A 股个股长表（封禁时可用 00 自动续传）
  ↓
02 长表转宽表，并生成复权价、市值等派生字段
  ↓
检查 data/benchmark.csv（中证500）是否已存在
  ↓
factor_screen.py：计算四大因子库 → 470 因子 RankIC 初筛 → 40 因子
  ├─ 可选：40 个入选因子逐个做 Top30 等权单因子回测
  ↓
准备 results/ff3/ff3_factors.csv
  ├─ 已有该缓存：直接使用
  └─ 没有缓存：rolling_top_weighted → optimizer1_heuristic → optimizer2_weights
                → ff3_regression
  ↓
main_strategy_a.py：一次完成 K 对比、TopN 对比、固定/滚动对比、
                    双基准对比、FF3 回归、IC 图和主策略持仓导出
  ↓
attribution_main.py：主策略四因子收益归因
  ↓
capacity_analysis.py：主策略交易成本与资金容量
  ↓
可选附录：xgb_strategy → xgb_riskweight → plot_main_xgb_compare
```

### 0.2 已有完整数据和缓存时，最短主线

先确认下列文件已经存在：

- `data/close_sh.csv`、`data/close_sz.csv` 及其余行情宽表；
- `data/csi300_daily.csv`；
- `data/benchmark.csv`，即中证 500 行情；
- `data/stk_company_info.csv`、`data/sse_stock_basic.csv`；
- `results/factor_pool/alpha191.npz`、`alpha158.npz`、`alpha101.npz`、`tsinghua.npz`、`meta.npz`；
- `results/factor_screen/screen_pass.csv`；
- `results/ff3/ff3_factors.csv`。

然后只需：

```powershell
python baseline/main_strategy_a.py
python baseline/attribution_main.py
python baseline/capacity_analysis.py
```

这三条分别生成主回测与全部主对比、主策略收益归因、主策略容量分析。XGBoost 和旧实验不必运行。

---

## 1. 环境与依赖

### 步骤 1.1：进入仓库并安装基础依赖

```powershell
cd "d:\桌面所有文件\大四上课程\量化交易技术与实践\a-share-multifactor-strategy"
python -m pip install -r requirements.txt
```

**对应文件：**

- `requirements.txt`：Baostock、pandas、NumPy、SciPy、Matplotlib、tqdm。

主策略还实际导入了 `statsmodels`，持仓 Excel 需要 Excel 读写引擎，因此建议补齐：

```powershell
python -m pip install statsmodels openpyxl
```

只有运行以下附加内容时才需要再装：

```powershell
python -m pip install xgboost pillow
```

- `xgboost`：XGBoost 附录，以及会导入 XGBoost 的旧 `final_pipeline.py`；
- `pillow`：旧报告脚本生成权重 GIF。

### 步骤 1.2：理解统一回测口径

| 项目 | 当前主策略设定 | 主要代码位置 |
| --- | --- | --- |
| 行情区间 | 2015-01-01～2025-12-31 | `baseline/price_volume_baseline.py` |
| 因子选择训练窗 | 2015–2019，固定方案只选一次 | `baseline/main_strategy_a.py`、`baseline/optimizer1_heuristic.py` |
| 样本外区间 | 2020–2025 | `baseline/rolling_multifactor.py`、`baseline/main_strategy_a.py` |
| 调仓 | 每月最后一个交易日 | `baseline/factor_lib/matrices.py` |
| 收益对齐 | 月末信号持有到下一月，`w[i-1] × r[i]` | `utils/utils.py` |
| 方向 | 只做多、满仓 | `baseline/optimizer2_weights.py` |
| 交易成本 | 单边 0.002，按漂移后换手扣费 | `utils/utils.py` |
| 基准 | 沪深 300 与中证 500 | `data_io/io_framework.py` |
| 最终持仓 | Top100，IVar 配权 | `baseline/main_strategy_a.py` |

---

## 2. 从原始数据开始：下载与宽表构建

### 步骤 2.1：先下载辅助数据

```powershell
python scripts/03_download_index_aux.py
```

**对应代码：**

- 入口：`scripts/03_download_index_aux.py`；
- 后续读取统一入口：`data_io/io_framework.py`、`data_io/__init__.py`。

**下载区间：**2015-01-01～2025-12-31。

**输出：**

| 输出文件 | 内容 | 后续用途 |
| --- | --- | --- |
| `data/csi300_daily.csv` | 沪深 300 日线 | 基准、Alpha191/清华部分因子 |
| `data/trade_calendar.csv` | 交易日历 | 日期检查与增量更新 |
| `data/stk_company_info.csv` | 行业分类快照 | 行业中性化 |
| `data/sse_stock_basic.csv` | 股票代码、上市日、退市日等 | 下载股票清单、剔除次新股 |

**为什么先跑 03：**01 下载个股时会优先复用 `sse_stock_basic.csv` 中的股票清单，并读取上市/退市日期来减少无效股本查询。

### 特别注意：03 不会下载中证 500 全历史文件

`data_io.load_benchmark(index="csi500")` 实际读取的是 `data/benchmark.csv`。当前仓库中：

- `03_download_index_aux.py` 只下载沪深 300；
- `05_append_wide.py` 会向 `benchmark.csv` 追加 2026 年中证 500 数据，但**不是全历史从零下载器**；
- 因此从零准备数据时，必须保留数据包已有的 `data/benchmark.csv`，或者另行用 Baostock 的 `sh.000905` 准备同格式、覆盖 2015–2025 的文件。

缺少它会影响主策略双基准比较、FF3 脚本和 XGBoost 附录。

### 步骤 2.2：下载沪深 A 股个股长表

正常情况直接运行全市场入口：

```powershell
python scripts/01_download_a_share.py 2 0.5
```

参数依次是“进程数、每只股票额外暂停秒数”。不加参数也可以：

```powershell
python scripts/01_download_a_share.py
```

默认 2 进程、额外暂停 0 秒。不要随意提高到 4 进程，源码明确记录过 Baostock 黑名单封禁问题。

**对应代码：**

- 全市场入口：`scripts/01_download_a_share.py`；
- 公共下载逻辑：`scripts/_baostock_common.py`；
- 可选分市场入口：`scripts/01a_download_sh.py`、`scripts/01b_download_sz.py`。

如果希望沪深两市分开执行，可用下面两条替代 01，而不是重复执行：

```powershell
python scripts/01a_download_sh.py 2 0.5
python scripts/01b_download_sz.py 2 0.5
```

**每只股票实际下载并合并三类数据：**

1. 不复权日线 OHLCV、成交额、换手率、交易状态、涨跌幅、ST、PE、PB；
2. 后复权因子 `backAdjustFactor`；
3. 四个季度的 `totalShare`、`liqaShare` 股本快照。

**输出：**`data/raw/{code}.csv`，每只股票一个长表，共 18 个字段：

```text
date, code, open, high, low, close, preclose, volume, amount,
turn, tradestatus, pctChg, isST, peTTM, pbMRQ,
backAdjustFactor, totalShare, liqaShare
```

**断点续传：**若文件已经存在且包含 `backAdjustFactor`、`totalShare`，默认跳过；`OVERWRITE=False`。若文件字段不完整，会重新补齐。

### 封禁时的自动续传方式

可用 00 替代手工反复启动 01：

```powershell
python scripts/00_auto_resume_download.py
```

**对应代码：**`scripts/00_auto_resume_download.py`。

它每 15 分钟探测一次封禁状态，解除后调用 01；读取 `data/_download_last_run.log`，直到发现“下载完成”。最多 200 轮。00 是守护包装器，不是另一种数据格式，也不是 01 之后还必须再跑的一步。

### 步骤 2.3：长表转宽表

```powershell
python scripts/02_pivot_to_wide.py
```

**对应代码：**

- 全市场入口：`scripts/02_pivot_to_wide.py`；
- 公共转换逻辑：`scripts/_pivot_common.py`；
- 可选分市场入口：`scripts/02a_pivot_sh.py`、`scripts/02b_pivot_sz.py`。

也可分市场执行，二者合起来替代 02：

```powershell
python scripts/02a_pivot_sh.py
python scripts/02b_pivot_sz.py
```

**转换前：**`data/raw/*.csv` 是“一只股票一个文件、一个交易日一行”的长表。

**转换后：**`data/{field}_{sh|sz}.csv` 是“行=日期、列=股票代码”的宽表，代码由 `sh.600000` 转成 `600000.SH`。

每个市场生成以下字段：

| 类型 | 字段前缀 |
| --- | --- |
| 原始行情 | `open`、`high`、`low`、`close`、`vol`、`amount` |
| 交易与估值 | `turnover_rate`、`pctChg`、`is_st`、`pe_ttm`、`pb` |
| 复权 | `adj_factor`、`adj_close` |
| 市值 | `total_mv`、`circ_mv` |

派生关系：

```text
adj_close = close × backAdjustFactor
total_mv  = 不复权 close × totalShare
circ_mv   = 不复权 close × liqaShare
```

### 步骤 2.4：进入因子计算前的数据口径检查

**对应代码：**`baseline/factor_lib/matrices.py`。

这一步由后面的 `factor_screen.py` 自动调用，不需要单独执行。它完成：

1. 合并沪深宽表；
2. `open/high/low/close` 统一乘 `adj_factor`，得到后复权价格；
3. 成交量除以复权因子，使 `vwap=amount/volume` 与后复权价格同尺度；
4. `amount`、`turnover_rate`、`total_mv`、`is_st` 保留原口径；
5. 停牌缺失不随意填 0；
6. 每月取最后一个交易日，形成月末日期序列。

**此处应核对的中间对比：**

- 不复权 `close` 用于原始数据与市值；后复权价格用于因子和收益，二者不能交叉；
- `close` 与 `adj_close` 的差别应来自复权因子；
- 沪深两市的日期、股票列在合并后应无重复；
- 主回测需要的 `close/open/high/low/vol/amount/adj_factor/turnover_rate/is_st` 必须存在；FF3 另需 `pb`、`total_mv`。

---

## 3. 计算 470 个候选因子并初筛为 40 个

### 步骤 3.1：计算四大因子库、月频化并做 RankIC 初筛

```powershell
python baseline/factor_screen.py
```

**主入口：**`baseline/factor_screen.py`。

**内部按以下顺序执行：**

1. `factor_lib/matrices.py` 构建日频矩阵和月末日期；
2. `factor_lib/runner.py` 逐因子计算，立即取月末截面，以 float32 写入 NPZ，避免同时保存约 470 个日频大矩阵；
3. `factor_screen.build_monthly()` 构造月频收益与可交易股票池；
4. `utils/data_standardize.py` 对每个因子做 MAD 去极值 → 行业去均值 → Z-score；
5. 用 t 月末因子与 t+1 月收益计算逐月 RankIC；
6. 分别统计全样本 2015–2025 和训练子样本 2015–2019 的 IC、ICIR、t 值；
7. 按全样本规则筛选：`|平均IC|≥0.05`、`|ICIR|≥0.5`、有效月数 `≥24`；
8. 对通过因子计算平均截面相关矩阵。

**四个因子家族及对应代码：**

| 因子库 | 数量 | 计算代码 | 缓存输出 |
| --- | ---: | --- | --- |
| Alpha191 | 189 | `baseline/factor_lib/alpha191pkg/alpha191_formulas.py`，底层算子在 `alpha_compute.py`、`alpha_formulas_utils.py` | `results/factor_pool/alpha191.npz` |
| Alpha158 | 158 | `baseline/factor_lib/alpha158.py` | `results/factor_pool/alpha158.npz` |
| Alpha101 | 101 | `baseline/factor_lib/alpha101.py` | `results/factor_pool/alpha101.npz` |
| 清华 22 因子 | 22 | `baseline/factor_lib/tsinghua.py` | `results/factor_pool/tsinghua.npz` |

公共算子与清洗在 `baseline/factor_lib/ops.py`；家族加载/合并在 `baseline/factor_lib/runner.py`；包入口为 `baseline/factor_lib/__init__.py`。

**初筛输出：**

| 输出 | 含义与中间对比 |
| --- | --- |
| `results/factor_pool/meta.npz` | 所有 NPZ 共用的月末日期与股票列 |
| `results/factor_screen/factor_summary.csv` | 全部候选的 IC/ICIR/t/覆盖度，以及“通过”标记 |
| `results/factor_screen/screen_pass.csv` | 通过初筛的 40 个因子及合成方向 |
| `results/factor_screen/family_digest.csv` | 四大家族候选数、通过数、最大绝对 ICIR 对比 |
| `results/factor_screen/ic_panel.csv` | 每个候选因子的逐月 RankIC |
| `results/factor_screen/ic_corr_matrix.csv` | 通过因子之间的平均截面相关 |

**运行后应检查：**候选总数为 470，`screen_pass.csv` 为 40 个；通过者的方向由全样本平均 RankIC 符号决定。

已有 NPZ 时，脚本默认复用。只有确实要从宽表重算时才运行：

```powershell
python baseline/factor_screen.py --force
```

只重算指定家族可使用 `--families`，例如：

```powershell
python baseline/factor_screen.py --families alpha101,alpha158 --force
```

注意：指定家族只重算这些 NPZ，但最终汇总会读取磁盘上所有已存在家族；不要把它理解为删除其他家族。

### 步骤 3.2：可选——40 个通过因子逐个做单因子 Top30 对照

如果步骤 3.1 已经生成 `screen_pass.csv`：

```powershell
python baseline/factor_screen.py --backtest-only
```

也可以在首次运行时一条命令完成“初筛 + 单因子回测”：

```powershell
python baseline/factor_screen.py --backtest
```

**对应代码：**`baseline/factor_screen.py` 中的 `single_factor_backtests()`，回测函数复用 `baseline/price_volume_baseline.py`。

**每个因子的处理：**预处理 → 用平均 IC 符号校准方向 → 每月选 Top30 → 等权 → 下一月持有 → 扣单边千二成本。

**输出：**

- `results/single_factor/{factor}/`：每个因子的绩效、净值和图；
- `results/single_factor/summary.csv`：40 个单因子统一对比，按夏普排序。

**这一步回答的问题：**多因子合成之前，单个通过因子直接用于只做多 Top30 时的收益、波动、夏普、回撤和换手如何。它不是最终组合，也不替代优化器一。

---

## 4. 准备 FF3 因子文件：主入口最容易漏掉的前置依赖

`baseline/main_strategy_a.py` 在扫描 K 之前就会读取：

```text
results/ff3/ff3_factors.csv
```

所以有以下两条路线。

### 路线 A：已有 FF3 缓存

只要 `results/ff3/ff3_factors.csv` 已存在，就不需要重跑本节其余命令，直接进入步骤 5。`main_strategy_a.py` 只复用其中的 MKT、SMB、HML、RF 做回归，不会重新构造 FF3。

### 路线 B：没有缓存，需要从零重建

当前 `ff3_regression.py` 的 `main()` **不仅构造三因子，还强制读取三条旧策略结果**。因此在不修改代码的前提下，按下面顺序执行：

```powershell
python baseline/rolling_top_weighted.py
python baseline/optimizer1_heuristic.py
python baseline/optimizer2_weights.py
python baseline/ff3_regression.py
```

这里应使用未设置历史实验环境变量的新终端，保持三个脚本的默认旧版输入/输出目录。

### 步骤 4.1：生成 S7 滚动对照

```powershell
python baseline/rolling_top_weighted.py
```

**代码：**`baseline/rolling_top_weighted.py`。

**做什么：**旧 38 因子池；每年用过去 5 年训练；`|ICIR|` 筛选 + 多头超额年化/多头 t 门控；按多头 t 加权；比较 Top10、Top50、Top100。

**关键输出：**`results/rolling_top/composite_factor.csv`，另有 `factor_selection.csv` 和各 TopN 回测目录。

### 步骤 4.2：生成旧版优化器一结果

```powershell
python baseline/optimizer1_heuristic.py
```

**代码：**`baseline/optimizer1_heuristic.py`。

**做什么：**默认旧 38 因子；训练窗门控、add/remove/swap 启发式搜索、共线约束、λ 权重收缩；比较 Top10/50/100，并比较 λ=0.2/0.3/0.5 与多头 t 权重。

**关键输出：**

- `results/optimizer1/factor_diagnostics.csv`；
- `results/optimizer1/factor_selection.csv`；
- `results/optimizer1/selection_summary.csv`；
- `results/optimizer1/composite_factor.csv`；
- `results/optimizer1/oos_performance.csv`、`sensitivity.csv`；
- FF3 下一步强制需要 `results/optimizer1/top100/holdings.csv`。

### 步骤 4.3：生成旧版优化器二八方法结果

```powershell
python baseline/optimizer2_weights.py
```

**代码：**`baseline/optimizer2_weights.py`。

**输入：**`results/optimizer1/composite_factor.csv`。

**比较内容：**

- 股票名单：Top10、Top50、Top100；
- 八种权重：EW、IV、IVar、GMVP、ERC、RB、MDP、MDCP；
- 协方差：36 个月、向对角收缩 0.2、单票权重上限 2/N；
- 另比较 GMVP Top10 的 24/36/60 月协方差窗口。

**关键输出：**

- `results/optimizer2/monthly_returns.csv.gz`；
- `results/optimizer2/comparison.csv`；
- `results/optimizer2/window_sensitivity.csv`、`window_annual.csv`；
- 各 `top{N}/{method}/holdings.csv`、绩效和图；
- FF3 下一步强制需要 `results/optimizer2/top10/GMVP/holdings.csv`。

### 步骤 4.4：构造 FF3 并做旧策略归因对比

```powershell
python baseline/ff3_regression.py
```

**代码：**`baseline/ff3_regression.py`。

**三因子构造：**可交易池内按规模 2 组、B/M=1/PB 3 组做 2×3 双重排序；市值加权；MKT 扣年化 2% 的月无风险利率；持有到下一月。

**同时比较：**旧优化器二 GMVP Top10、旧优化器一 Top100、S7 Top100、沪深 300、中证 500；回归使用 Newey-West HAC 滞后 3 期。

**输出目录：**`results/ff3/`，包括：

- `ff3_factors.csv`、`ff3_factor_stats.csv`；
- `strategy_monthly_returns.csv`、`ff3_regression.csv`；
- `ff3_factor_cum.png`、`ff3_alpha.png`、`ff3_loadings.png`、`ff3_main_fit.png`。

> 此脚本说明文字中的“最终主策略 GMVP Top10”是旧阶段表述。当前主策略以步骤 5 的固定 K=4、IVar、Top100 为准。

---

## 5. 当前最终主策略：一个入口完成全部核心对比

```powershell
python baseline/main_strategy_a.py
```

**主入口：**`baseline/main_strategy_a.py`。

**主要依赖：**

- 因子池接入：`baseline/factor_pool_source.py`；
- RankIC 与合成：`baseline/rolling_multifactor.py`；
- 分组多头诊断：`baseline/rolling_top_weighted.py`；
- 因子筛选：`baseline/optimizer1_heuristic.py`；
- 个股配权：`baseline/optimizer2_weights.py`；
- FF3 回归：`baseline/ff3_regression.py`；
- 预处理：`utils/data_standardize.py`；
- 净值、换手与费用：`utils/utils.py`；
- 基准读取：`data_io/io_framework.py`。

下面 5.1～5.5 都是这一条命令**内部依次完成的步骤**，不要再分别重复运行。

### 步骤 5.1：读取 40 因子并构造训练诊断量

代码首先调用 `factor_pool_source.load_pool(mask_valid=True)`：

1. 读取四个 NPZ；
2. 只保留 `screen_pass.csv` 中的 40 个因子；
3. 用同一可交易池掩码屏蔽不可交易股票；
4. 逐因子做 MAD、行业中性化、Z-score；
5. 预计算 RankIC、top/bottom 分组超额、多空序列、规模暴露和逐月相关矩阵；
6. 对 2020–2025 各年分别构造“过去 5 年”训练诊断与平均相关矩阵。

可交易池条件为：非 ST、有成交量和成交额、上市满 120 个交易日、60 日 ADV 高于当月横截面 20% 分位。

优化器一门控为：训练窗 `|ICIR|≥0.5`、多头年化 `>0`、多头 t `≥1`、多空波动不高于候选池 70% 分位、`|规模β|≤0.30`；搜索时两两相关不超过 0.7。

### 步骤 5.2：对比因子数量 K，确定 K=4

固定“2015–2019 选一次，2020–2025 冻结”，同时固定 ICIR 收缩权重、IVar、Top100，只改变 K：

```text
K = 4, 5, 6, 8, 10, 12, 15, 20
```

每个 K 都重新求解因子集合，构建合成分数，回测并做 FF3 回归，比较：

- 实际入选因子数；
- 累计/年化收益、年化波动、夏普、最大回撤；
- FF3 年化 alpha 与 p 值。

**输出：**

- `results/main_strategy/k_curve.csv`；
- `results/main_strategy/k_curve.png`、`k_curve_en.png`。

**主策略选择：**K=4。K=20 时合格因子不足 20，实际数量可能少于名义 K，所以要看 `K实际`，不能只看横轴标签。

### 步骤 5.3：对比持仓数量 TopN，确定 Top100

固定 K=4、固定因子、ICIR 权重和 IVar，只改变持股数量：

```text
TopN = 20, 30, 50, 100, 150, 200
```

比较累计/年化收益、波动、夏普和最大回撤。

**输出：**

- `results/main_strategy/topn_curve.csv`；
- `results/main_strategy/topn_curve.png`、`topn_curve_en.png`。

**主策略选择：**Top100。此步骤与 5.2 是分开的单变量敏感性比较，不是把所有 K×TopN 做笛卡尔积。

### 步骤 5.4：固定因子 vs 滚动因子 vs 双基准 vs FF3

代码构造四组月收益：

1. **固定因子主策略：**只用 2020 年对应的 2015–2019 训练结果，K=4 因子与权重在 2020–2025 冻结；
2. **滚动对照：**每年用过去 5 年重新选 K=4 并重估权重；
3. **沪深 300：**`data/csi300_daily.csv`；
4. **中证 500：**`data/benchmark.csv`。

主策略最终四因子：

```text
a101_040、a101_088、alpha_097、a158_cord20
```

合成时先按训练期 IC 方向取正负号，再用 λ=0.3 的 ICIR 权重向等权收缩；个股在 Top100 内按过去 36 个月收益的逆方差配权。回测用上月末权重乘本月收益，并按权重漂移后的换手扣单边千二费用。

**对比指标：**收益、波动、夏普、最大回撤、相对两个基准的年化超额；固定与滚动策略另做 FF3 alpha、t、p、R²、95% 置信区间比较。

**输出：**

| 输出 | 内容 |
| --- | --- |
| `results/main_strategy/final_compare.csv` | 四组对象的最终绩效、超额与 FF3 结果 |
| `results/main_strategy/monthly_pnl.csv` | 四组对象逐月收益，后续合并图也使用它 |
| `results/main_strategy/holdings_main.xlsx` | 主策略逐月实际持仓和 IVar 权重 |
| `results/main_strategy/nav_compare.png` | 固定、滚动、双基准净值 |
| `results/main_strategy/drawdown.png` | 四组回撤 |
| `results/main_strategy/nav_drawdown_main.png` | 仅主策略与双基准的净值—回撤双面板 |
| `results/main_strategy/ff3_alpha.png`、`ff3_alpha_en.png` | 固定与滚动的 FF3 alpha 和置信区间 |

**用于核对现有结果的锚点：**主策略样本外累计约 +89.46%、年化约 11.24%、夏普约 0.543、最大回撤约 -26.43%；FF3 alpha 约 -0.10%、p≈0.967。数据、依赖或代码改变后结果可能变化，应始终以新生成的 CSV 为准。

### 步骤 5.5：入选因子的样本外 IC 对比

主入口最后读取 K=4 的因子名单，画：

- 四因子逐月 RankIC、均值线和 ICIR；
- 因子 × 年份的平均 RankIC 热力图；
- 按样本外平均绝对 IC 选前三因子，画单期 IC 与累计 IC。

**输出：**

- `factor_ic_grid.png`、`factor_ic_grid_en.png`；
- `factor_ic_yearly_heatmap.png`、`factor_ic_yearly_heatmap_en.png`；
- `ic_panels_top3.png`。

这些文件都位于 `results/main_strategy/`。这一步比较的是因子预测能力，不是另一套交易组合。

---

## 6. 主策略之后的归因与容量分析

### 步骤 6.1：四因子收益归因与时变暴露

```powershell
python baseline/attribution_main.py
```

**代码：**`baseline/attribution_main.py`。

**前置输入：**

- `results/main_strategy/holdings_main.xlsx`；
- 四个主因子 NPZ 与 `screen_pass.csv`；
- 同一月频收益和可交易池。

**过程：**每月用上一月末四因子标准化暴露对本月个股收益做横截面回归；计算实际持仓加权暴露；把组合收益拆成四因子贡献、截距和残差；再按年比较暴露。

**输出目录：**`results/attribution_main/`：

- `attribution_monthly.csv`、`attribution_summary.csv`；
- `factor_contrib_bar.png`、`factor_contrib_bar_en.png`；
- `exposure_heatmap.png`、`exposure_heatmap_en.png`。

**中间对比：**四个因子谁贡献正/负、贡献是否显著、各年暴露是否稳定。这里是月贡献算术汇总，不等于直接对净值做复利拆分。

### 步骤 6.2：交易成本、市场冲击与资金容量

```powershell
python baseline/capacity_analysis.py
```

**代码：**`baseline/capacity_analysis.py`。

**前置输入：**主策略持仓 Excel、`data/amount_{sh|sz}.csv`、`close` 与 `adj_factor`。

**过程与对比：**

1. 用收益漂移后的权重差计算换手；
2. 由成交额计算 60 日 ADV；
3. 扫描 AUM：1、3、5、10、20、30、50、100 亿元；
4. 扫描平方根冲击参数 k=5/10/20 bp；
5. 比较参与率、95 分位参与率、超 5%/10% 参与率比例、年化冲击成本和扣冲击后的净年化。

**输出目录：**`results/capacity/`：`capacity.csv`、`capacity.png`、`capacity_en.png`。

---

## 7. 可选附录：40 因子 XGBoost 与主策略对照

> XGBoost 使用 40 个因子且持有 Top30，不是当前四因子 Top100 主策略，也不是只改变一个变量的消融实验。

按顺序执行：

```powershell
python baseline/xgb_strategy.py
python baseline/xgb_riskweight.py
python baseline/plot_main_xgb_compare.py
```

### 步骤 7.1：滚动训练 XGBoost

**代码：**`baseline/xgb_strategy.py`。

- 特征：40 个初筛因子，按初筛方向对齐并标准化；
- 标签：t 月末特征预测 t+1 月原始收益，当前 `LABEL_MODE="raw"`；
- 训练：每年重训，过去 5 年滚动窗；
- 回测：预测分数 Top30 等权、单边千二；
- 对比：沪深 300、中证 500、FF3 alpha，并保存各年特征重要性。

**输出目录：**`results/xgb_strategy/`：`performance.csv`、`feature_importance.csv`、`nav_compare.png`、`composite_xgb.csv`。

### 步骤 7.2：同一 XGBoost 分数下比较四种股票权重

**代码：**`baseline/xgb_riskweight.py`。

固定 XGBoost Top30 名单，比较 EW、IVar、GMVP、MDCP；统一计算绩效和 FF3，并导出满足回撤条件中年化最高者的持仓。

**输出目录：**`results/xgb_riskweight/`：`summary.csv`、`pnl.csv`、`riskweight_compare.png`、最优方法的持仓 CSV/XLSX 和宽表 XLSX。

### 步骤 7.3：主策略与 XGBoost 附录合并图

**代码：**`baseline/plot_main_xgb_compare.py`。

读取而不重算：`main_strategy/monthly_pnl.csv` 和 `xgb_riskweight/pnl.csv`。

**输出：**`results/main_strategy/main_vs_xgb_top30.png` 和 `main_vs_xgb_top30_en.png`。左侧是主策略及双基准，右侧是 XGBoost 四种权重。

---

## 8. 历史研究链路：需要复现旧对比时再运行

以下脚本都有归宿，但**不影响当前主策略结果生成**。建议另开终端运行带环境变量的历史链，结束后不要再复用该终端的变量配置。

### 8.1 旧 38 因子静态基线与单因子诊断

```powershell
python baseline/price_volume_baseline.py
python baseline/factor_longshort.py
python baseline/optimizer_factor_selection.py
```

| 顺序 | 代码 | 对比内容 | 主要输出 |
| --- | --- | --- | --- |
| 1 | `baseline/price_volume_baseline.py` | 38 因子全样本 RankIC/ICIR、五分组、选因子等权合成、Top10 多头基线 | `results/baseline/factor_summary.csv`、`composite_factor.csv`、绩效与净值 |
| 2 | `baseline/factor_longshort.py` | 每个旧因子方向校准后的五分组多空年化、夏普、t、胜率、回撤 | `results/baseline/longshort.csv` |
| 3 | `baseline/optimizer_factor_selection.py` | S0～S7 筛选规则、ICIR/多头 t 权重及 TopN 扫描；属于全样本内实验 | `results/optimizer/selection_compare.csv` 等 |

第三个脚本依赖前两个生成的 `factor_summary.csv` 和 `longshort.csv`，不能跳到最前。

### 8.2 口径修复的 2×2 消融与因子重叠审计

两者可独立运行，但都基于旧 38 因子：

```powershell
python baseline/ablation_attribution.py
python baseline/factor_corr_audit.py
```

- `ablation_attribution.py`：容量过滤开/关 × IC 与合成口径统一/分裂，共四组；输出 `results/ablation/comparison.csv` 和四组明细。
- `factor_corr_audit.py`：WorldQuant 精选、华泰与扩展现量价因子之间的平均 Spearman 相关，列出 |corr|≥0.7 配对、聚类，并比较全样本/训练期 IC；输出 `results/rescreen/`。

### 8.3 独立复现“新因子池固定/滚动 + 优化器一/二”旧报告

当前主入口已经包含最终的固定/滚动对比。只有需要旧分目录报告时才运行下面整条 PowerShell 链：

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

**对应关系：**

- `rolling_multifactor.py`：每年重选因子与 ICIR 权重，年内月频换股；
- `fixed_factor.py`：2015–2019 只选一次，此后冻结；
- `compare_rolling_fixed.py`：读取 `rolling_pool`、`fixed_pool`，输出总绩效、年度收益、净值和沪深 300 对比到 `results/rolling_vs_fixed/`；
- `optimizer1_heuristic.py`：在 40 因子池上生成 `optimizer1_pool`；
- `optimizer2_weights.py`：在 `optimizer2_pool` 比较八权重和 TopN；
- `strategy_vs_benchmark.py`：比较固定 Top30、滚动 Top30、优化器二 Top50 IVar/EW、双基准与 FF3，输出 `results/benchmark_compare/`。

注意：`fixed_factor.py` 默认因子源是 `factor_pool`，而 `rolling_multifactor.py` 默认是 `legacy`。若不做上面的显式设置，直接比较两者会混入“因子源不同”这一变量。

### 8.4 旧优化器二过程图、旧收益归因、市场中性分支

先确保步骤 4 的默认旧 `optimizer1`、`optimizer2` 和 `rolling_top` 结果已生成，再按需运行：

```powershell
python baseline/report_extras.py
python baseline/return_attribution.py
python baseline/factor_ic_report.py
python baseline/market_neutral.py
```

| 代码 | 前置与对比 | 输出 |
| --- | --- | --- |
| `baseline/report_extras.py` | 读取旧优化器二 GMVP/EW Top10、八方法 comparison；画净值回撤、调仓只数、权重、有效前沿 | `results/optimizer2/extras/` |
| `baseline/return_attribution.py` | 读取旧 `optimizer1/factor_selection.csv` 和 GMVP Top10 实际权重，做逐月横截面收益拆解 | `results/attribution/` |
| `baseline/factor_ic_report.py` | 读取旧优化器一逐年入选表，比较样本外 RankIC、Pearson IC、年度 IC 和入选年份 | `results/factor_ic/` |
| `baseline/market_neutral.py` | 读取旧 GMVP Top10 持仓与月收益；24 月滚动 β，比较不对冲、沪深300/中证500对冲及 0/2/4/6/8% 基差 | `results/market_neutral/` |

它们都不是当前 `holdings_main.xlsx` 的归因脚本；当前主策略归因应使用步骤 6.1 的 `attribution_main.py`。

### 8.5 参数搜索与精简策略实验

这些脚本都依赖 40 因子池和 `results/ff3/ff3_factors.csv`，除特别说明外可独立执行：

| 代码 | 运行命令 | 对比矩阵 | 输出目录 |
| --- | --- | --- | --- |
| `baseline/final_pipeline.py` | `python baseline/final_pipeline.py` | 固定/滚动 × K=3/4/5/6/8/10；再比较 EW/IVar × TopN=10/15/20/30/50/100、双基准和 FF3 | `results/final_pipeline/` |
| `baseline/search_10pct.py` | `python baseline/search_10pct.py` | 固定/滚动 × K=4/5/10 × ICIR/多头t × EW/IVar × Top30/50/100，共 72 组 | `results/search_10pct/` |
| `baseline/compact_strategy.py` | `python baseline/compact_strategy.py` | 固定因子 N=5/6/8/10 × ICIR/longt/EW 因子权重，Top30 等权 | `results/compact_strategy/` |
| `baseline/compact_topn.py` | `python baseline/compact_topn.py` | 固定因子 N=5/10 × EW/longt × TopN=10/15/20/30/50 | `results/compact_strategy/topn_sensitivity.*` |
| `baseline/factor_count_sensitivity.py` | `python baseline/factor_count_sensitivity.py` | 滚动 K=3/4/5/6/8/10，Top30 等权，比较跨年去重因子数、双基准超额和 FF3 | `results/factor_count_sensitivity/` |
| `baseline/final_report.py` | `python baseline/final_report.py` | 线性固定 N=5/10 EW、XGBoost EW、XGBoost+IVar、双基准和 FF3 | `results/final/` |

`final_report.py` 若要包含 XGBoost 两组，必须先有 `results/xgb_strategy/composite_xgb.csv` 与 `feature_importance.csv`；否则只能跳过 XGBoost 部分。这里的“final”是历史命名，最终主线仍以 `main_strategy_a.py` 为准。

### 8.6 七宗罪与回撤审计：默认也是旧 WQ Top30 配置

两个脚本默认读取：

```text
results/optimizer1_wq03/composite_factor.csv
results/optimizer2_wq03_top30/top30/IVar/holdings.csv
```

若这些结果不存在，可先用下面历史配置生成，再运行审计：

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

**七宗罪脚本：**`baseline/seven_sins_audit.py`。

比较幸存者偏差、正确/滞后/未来信号、分年度收益、0～0.8% 单边费率、多重检验、极端月份贡献、不可实现空头收益等；输出 `results/audit/`。可用 `AUDIT_HOLDINGS`、`AUDIT_COMPOSITE` 环境变量改输入，但默认结论对应上述旧 WQ 配置。

**回撤脚本：**`baseline/drawdown_audit.py`。

比较 Sortino、CVaR95、最长水下期；默认 40 组随机资产子集与连续 36 月窗口，每组比较 EW/IVar/GMVP；另看 2020Q1、2022、2024Q1 压力区间。输出 `results/audit/drawdown/`。`DDA_GROUPS`、`DDA_WINDOW`、`DDA_ASSETS`、`DDA_TOP_N` 只控制随机实验参数，不会改变写死的旧持仓路径。

---

## 9. 课程实验基线对照（项目早期简单基线）

> 位置：`../课程实验/code/`（相对主仓 `a-share-multifactor-strategy/` 位于上一级目录）。
>
> 这些是项目早期、在课程框架（`../课程实验/utils/`、`../课程实验/data_io/`）下写的简单策略基线，展示了从单因子择时、风格暴露到多因子选股的演进。它们是**对照**，不是当前主策略的前置步骤，不运行它们也不影响主策略复现。
>
> **口径差异（重要）：**课程数据以沪市为主、深市由 `etl_sz.py` 补齐；股票池过滤、交易成本（课程动量基线用单边 0.003，主策略 0.002）、因子池和配权方法都与主策略不同。因此课程基线的结果只能作**方向性对照**，不能与主仓 `results/main_strategy/final_compare.csv` 直接横向比较。
>
> 运行前提：`../课程实验/data/` 下已存在所需宽表（`close_sh.csv`、`adj_factor_sh.csv` 等，以及 `benchmark.csv`）。若深市数据缺失，先跑 `etl_sz.py`（见 9.4）；若整体缺数据，可把主仓 `data/` 的宽表复制到该目录，或用主仓下载管线生成后拷过去。

### 9.1 动量多因子基线：`momentum_strategy.py`

最接近主策略框架的早期基线，支持沪市 / 深市 / 全 A 三个股票池各跑一遍。

**文件：**`../课程实验/code/momentum_strategy.py`。

**因子池（19 个，全部为动量/反转类，由 `compute_momentum_factors()` 计算）：**

| 类别 | 因子 |
| --- | --- |
| 华泰动量（13） | `return_1/3/6/12m`、`wgt_return_1/3/6/12m`、`exp_wgt_return_3/6/12m`、`HAlpha` |
| Alpha101（6） | `Alpha4`、`Alpha9`、`Alpha20`、`Alpha30`、`Alpha35`、`Alpha101` |

**配置（写在脚本顶部常量里，切换市场需改源码后重跑）：**`MARKET = "all"`（或 `"sh"` / `"sz"`）；区间 `2015-01-01 ~ 2025-12-31`；`TOP_N = 30`；`COMSN = 0.003`；`NUM_GROUP = 5`；选因子阈值 `icir_threshold = 0.2`。

**流程：**载入 `../课程实验/data/` 宽表 → 月末采样（后复权价 = `close × adj_factor`）→ 可交易池过滤（非 ST、有成交、成交额 ≥ 1 万）→ 计算 19 个因子 → 调用 `utils/FactorTest.factor_test` 做 IC / 五分组 / 多空检验 → 按 `|RankIC IR| ≥ 0.2` 入选（不足 3 个时取 ICIR 绝对值最高的 3 个）→ 按 RankIC 方向对齐后等权合成 → Top30 等权、月末调仓，用 `utils/utils.calc_nav` 扣单边千三费用 → 输出绩效与净值图。

**运行：**

```powershell
cd "d:\桌面所有文件\大四上课程\量化交易技术与实践\课程实验\code"
python momentum_strategy.py
```

切换市场：把顶部 `MARKET` 改为 `"sh"` 或 `"sz"` 后重跑，三次分别得到三套结果；深市数据从 2020 年起，脚本会自动对齐实际起始日。

**输出：**`../课程实验/output/momentum/{all,sh,sz}/` 下各有：

- `factor_summary.csv`：每个因子的 RankIC / NormalIC / 多空月均收益的均值、标准差、ICIR、p+；
- `composite_factor.csv`：入选因子等权合成后的月频因子面板；
- `performance.csv`：累计收益、年化收益、年化波动、夏普、最大回撤、年化换手；
- `nav.png`：策略净值 vs 沪深 300 基准净值。

**与主策略的对照点：**这是主策略“因子检验 → ICIR 筛选 → 方向对齐 → 合成 → TopN 选股”框架的早期原型。相比主策略：因子池只有 19 个动量类（主策略 470 → 40 → 4）、用等权合成（主策略用 λ=0.3 的 ICIR 收缩权重）、Top30 等权（主策略 Top100 + IVar）、无优化器一门控与共线性约束、单边千三成本、股票池无 ADV 分位剔除和上市 120 日限制。主策略正是在这条基线的框架上逐步扩展而来。

### 9.2 简单择时与风格基线：`lab01` / `lab02` / `lab03`

三个脚本对应课程 Part I / II / III，按顺序运行，输出都落在 `../课程实验/output/` 根目录。

| 脚本 | 基线内容 | 主要输出 | 对照意义 |
| --- | --- | --- | --- |
| `code/lab01_ma20.py` | 沪深 300 指数 MA20 / MA30 均线择时，信号滞后一日以避免未来函数 | `part1_price_ma20.png`、`part1_price_ma30.png`、`part1_ma20_nav.png`、`part1_ma30_nav.png` | 最朴素的择时基线：均线择时 vs 买入持有 |
| `code/lab02_return_smallcap.py` | 个股收益统计 + 沪市最小市值 100 只等权组合 | `part2_return_hist.png`、`part2_small_cap_performance.csv`、`part2_small_cap_nav.png` | 单纯市值风格暴露的收益，提示主策略的中小盘定位来源 |
| `code/lab03_beta_portfolio.py` | 均值方差可行集、滚动 Beta、Beta-one 组合 | `part3_mean_variance.png`、`part3_feasible_set.png`、`part3_rolling_beta.png`、`part3_beta_one_weights.csv`、`part3_beta_one_portfolio.png`、`part3_beta_one_nav.png` | 风险/收益权衡与 Beta 中性化的概念验证，对应主策略最终未采用的市场中性分支 |

```powershell
cd "d:\桌面所有文件\大四上课程\量化交易技术与实践\课程实验\code"
python lab01_ma20.py
python lab02_return_smallcap.py
python lab03_beta_portfolio.py
```

三者都从 `../课程实验/data/` 读取：`lab01` 用 `csi300_daily.csv`，`lab02` / `lab03` 用沪市宽表与个股长表。

### 9.3 因子研究与配权流程基线：`lab04` / `lab05` / `lab06`

| 脚本 | 内容 | 输出目录 | 对照意义 |
| --- | --- | --- | --- |
| `code/lab04_framework.py` | 离线均值方差实验：有效前沿、切点组合权重、资本市场线 CAL、滚动窗口权重 | `../课程实验/output/lab04/`（`frontier.csv/png`、`weights.csv`、`summary.csv`、`cal.csv/png`、`window_weights.csv/png`、`sample_info.csv`） | 资金配置优化的理论基线，主仓 `optimizer2_weights.py` 的八法配权是其工程化扩展 |
| `code/lab05_framework.py` | 按 `# %%` 分段运行：日频 BP 横截面回归（L05-BP、L05-BP-MV）→ 评分选股组合（L05-00，输出持仓/净值/绩效）→ 月度回归与风险分解（L05-01~06） | `../课程实验/output/lab05/`（`score_holdings.csv`、`score_nav.csv`、`score_performance.csv`、`daily_bp_*`、`factor_returns.csv` 等） | 单因子横截面回归与组合归因的完整流程，对应主仓的 `return_attribution.py` / `attribution_main.py` |
| `code/lab05_practice2_example1.py` | 实践二示例：BP + 市值多因子建模与因子收益解释 | `../课程实验/output/lab05/practice2_example/`（`score_nav.png`、`monthly_factor_returns.png`、`portfolio_attribution.png`） | 多因子回归归因的课堂示例 |
| `code/lab06_practice_example.py` | 课堂演示：因子预处理（去极值 / 标准化 / 行业中性）、IC、五分组、多空检验 | 不落盘 | 纯教学演示，无需作为基线复跑 |

**运行注意：**`lab04_framework.py`、`lab05_framework.py` 的注释都写明“在 Spyder 中按 `# %%` 分段运行 / 跑整个文件”。其中 `lab05_framework.py` 的评分选股分段里有 `from data_loader import load_panel, DATA_DIR, OUTPUT_DIR`，但当前 `../课程实验/code/` 目录下**没有 `data_loader.py` 模块**——`output/lab05/` 里的文件是历史运行留下的。若要从零重跑该分段，需先恢复 `data_loader` 模块，或把该分段改为直接引用 `../课程实验/data/`，否则整文件运行会在该处报 `ModuleNotFoundError`。`lab01`～`lab04`、`momentum_strategy.py` 无此问题，可直接 `python` 运行。

### 9.4 数据准备与废弃脚本（非基线，仅说明归宿）

| 脚本 | 作用 | 是否需要为基线重跑 |
| --- | --- | --- |
| `code/etl_sz.py` | 深市 ETL：把外部 `data备份/raw/sse_daily_2/` 下的 `sz.*.csv` 汇总成 `close_sz` 等宽表，并用 `pctChg` 累乘重构后复权价反推 `adj_factor`。**输入目录写死为** `d:\桌面所有文件\大四上课程\量化交易技术与实践\data备份\raw\sse_daily_2`。 | 仅当 `../课程实验/data/` 缺深市宽表时；主仓 `scripts/02` 已有等价产物，可直接拷过去替代 |
| `code/lec01_download.py` | 课程作业：用 Baostock 下载沪市 A 股日线到 `data/raw/sse_daily/` | 仅课程作业复现；主策略下载用主仓 `scripts/01` |
| `quant1.py`（位于 `../课程实验/` 根目录，不在 `code/`） | 临时下载测试脚本，内容重复且不完整 | 不需要运行 |
| `code/lab05_practice2_example(没用了).py` | 文件名已标注“没用了”，是 `lab05_practice2_example1.py` 的废弃旧版 | 不要运行 |

---

## 10. 可选：更新到 2026 年并生成最新持仓

> 只为复现 2020–2025 期末主结果时，不要执行本节。`05_append_wide.py` 会修改现有宽表，`06_regen_factor_pool.py` 会重写因子 NPZ。

严格按顺序：

```powershell
python scripts/04_download_incremental.py 2 0.3
python scripts/05_append_wide.py
python scripts/06_regen_factor_pool.py
python scripts/07_gen_latest_holdings.py
```

| 顺序 | 代码 | 输入 → 输出 | 注意事项 |
| --- | --- | --- | --- |
| 1 | `scripts/04_download_incremental.py` | 现有宽表股票列 + Baostock → `data/raw_incr/{code}.csv` | 已有股票补 2026-01-01～2026-10-30；新缺失股票补 2015 起历史；不下载新股本；支持断点续传 |
| 2 | `scripts/05_append_wide.py` | `raw_incr` + 原宽表 → 更新后的 `data/*.csv` | 同日新值覆盖旧值；派生市值用旧股本前向填充；追加沪深300/中证500/日历，刷新行业和基本资料 |
| 3 | `scripts/06_regen_factor_pool.py` | 延伸至 2026-10-30 的宽表 → 重算四个 NPZ | 只在月末面板追加新行，保留旧历史值；不重新生成 `screen_pass.csv` |
| 4 | `scripts/07_gen_latest_holdings.py` | 固定 K=4 主逻辑 + 延伸因子池 → 2026 持仓 | 先将重算的 2020–2025 持仓与 `holdings_main.xlsx` 回归校验，再输出新持仓 |

**第七步输出：**

- `results/main_strategy/holdings_2026.xlsx`；
- `results/main_strategy/holdings_extended.xlsx`。

最新信号日为 2026-10-30，对应下一月模拟持仓。它跳过 K/TopN 曲线、画图和 FF3，不覆盖原主回测结果。

---

## 11. 全脚本覆盖清单（主仓脚本；课程实验基线见第 9 节）

下面用于反向检查“是否有脚本没有说明”。标记含义：**主线**=当前最终回测必跑或直接依赖；**条件前置**=只有缺对应缓存时才跑；**可选**=诊断/附录/更新；**历史**=旧研究对照；**模块**=被导入，不单独执行。

### 11.1 `scripts/` 数据入口与公共模块

| 文件 | 分类 | 本文位置与职责 |
| --- | --- | --- |
| `scripts/00_auto_resume_download.py` | 可选 | 2.2；封禁后自动续传 01 |
| `scripts/01_download_a_share.py` | 主线（从零） | 2.2；沪深全市场长表下载 |
| `scripts/01a_download_sh.py` | 01 的替代 | 2.2；仅沪市 |
| `scripts/01b_download_sz.py` | 01 的替代 | 2.2；仅深市 |
| `scripts/02_pivot_to_wide.py` | 主线（从零） | 2.3；全市场宽表 |
| `scripts/02a_pivot_sh.py` | 02 的替代 | 2.3；仅沪市宽表 |
| `scripts/02b_pivot_sz.py` | 02 的替代 | 2.3；仅深市宽表 |
| `scripts/03_download_index_aux.py` | 主线（从零） | 2.1；沪深300、日历、行业、基本资料 |
| `scripts/04_download_incremental.py` | 可选 | 10；2026 增量长表 |
| `scripts/05_append_wide.py` | 可选 | 10；合并增量并更新辅助数据 |
| `scripts/06_regen_factor_pool.py` | 可选 | 10；延伸四个因子 NPZ |
| `scripts/07_gen_latest_holdings.py` | 可选 | 10；生成 2026 持仓 |
| `scripts/_baostock_common.py` | 模块 | 2.1～2.2；下载、重试、熔断、断点续传公共函数 |
| `scripts/_pivot_common.py` | 模块 | 2.3；长表读取、字段映射和派生宽表 |

### 11.2 `baseline/` 顶层策略与分析脚本

| 文件 | 分类 | 本文位置与职责 |
| --- | --- | --- |
| `baseline/main_strategy_a.py` | **主线** | 5；当前最终主策略及核心对比总入口 |
| `baseline/plot_monthly_returns_table.py` | 主线后分析 | 5 后；生成 2020–2025 月度收益表，以及相对双基准的 Beta、上下行捕获率和攻防定位指标 |
| `baseline/plot_nav_drawdown_annual.py` | 主线后分析 | 5 后；生成净值、回撤、相对净值与年度收益/超额综合图及底数 CSV |
| `baseline/factor_screen.py` | **主线** | 3；470 因子计算/加载、初筛和可选单因子回测 |
| `baseline/factor_pool_source.py` | 主线模块 | 5.1；把 40 因子和可交易池接入主策略 |
| `baseline/price_volume_baseline.py` | 主线依赖/历史入口 | 1、3、8.1；公共常量、月频、股票池、旧 38 因子与回测函数 |
| `baseline/rolling_multifactor.py` | 主线依赖/历史入口 | 5、8.3；RankIC、合成、固定/滚动公共逻辑 |
| `baseline/rolling_top_weighted.py` | 主线依赖/条件前置 | 4.1、5、8；分组超额与 S7 旧入口 |
| `baseline/optimizer1_heuristic.py` | 主线依赖/条件前置 | 4.2、5、8；门控、启发式选因子与 λ 收缩 |
| `baseline/optimizer2_weights.py` | 主线依赖/条件前置 | 4.3、5、8；IVar 与八方法配权 |
| `baseline/ff3_regression.py` | 主线依赖/条件前置 | 4.4；FF3 构造与回归函数 |
| `baseline/attribution_main.py` | 主线后分析 | 6.1；当前主策略四因子归因 |
| `baseline/capacity_analysis.py` | 主线后分析 | 6.2；当前主策略容量 |
| `baseline/xgb_strategy.py` | 可选附录 | 7.1；40 因子 XGBoost |
| `baseline/xgb_riskweight.py` | 可选附录 | 7.2；XGBoost 四权重比较 |
| `baseline/plot_main_xgb_compare.py` | 可选附录 | 7.3；主策略与 XGB 合并图 |
| `baseline/fixed_factor.py` | 历史 | 8.3；独立固定因子旧报告 |
| `baseline/compare_rolling_fixed.py` | 历史 | 8.3；独立固定/滚动目录对比 |
| `baseline/strategy_vs_benchmark.py` | 历史 | 8.3；旧池策略、双基准和 FF3 汇总 |
| `baseline/optimizer_factor_selection.py` | 历史 | 8.1；S0～S7 规则实验 |
| `baseline/factor_longshort.py` | 历史 | 8.1；旧 38 因子多空诊断 |
| `baseline/factor_corr_audit.py` | 历史 | 8.2；旧因子重叠审计 |
| `baseline/ablation_attribution.py` | 历史 | 8.2；容量×口径 2×2 消融 |
| `baseline/report_extras.py` | 历史 | 8.4；旧优化器二过程图 |
| `baseline/return_attribution.py` | 历史 | 8.4；旧 GMVP Top10 收益归因 |
| `baseline/factor_ic_report.py` | 历史 | 8.4；旧逐年因子 IC 报告 |
| `baseline/market_neutral.py` | 历史/未采用分支 | 8.4；期货对冲与基差敏感性 |
| `baseline/final_pipeline.py` | 历史 | 8.5；早期统一网格实验 |
| `baseline/search_10pct.py` | 历史 | 8.5；72 组年化目标搜索 |
| `baseline/compact_strategy.py` | 历史 | 8.5；精简固定因子与权重实验 |
| `baseline/compact_topn.py` | 历史 | 8.5；精简策略 TopN 敏感性 |
| `baseline/factor_count_sensitivity.py` | 历史 | 8.5；旧滚动 K 敏感性 |
| `baseline/final_report.py` | 历史 | 8.5；旧线性/XGB 最终报告 |
| `baseline/seven_sins_audit.py` | 历史审计 | 8.6；旧 WQ Top30 七宗罪 |
| `baseline/drawdown_audit.py` | 历史审计 | 8.6；旧 WQ Top30 随机回测与压力测试 |

### 11.3 支撑库文件：不需要逐个点运行，但主流程会导入

| 文件/目录 | 作用 |
| --- | --- |
| `data_io/io_framework.py` | 读取宽表和 csi300/csi500/csi200 基准；其 `__main__` 只是 IO 示例，不是策略步骤 |
| `data_io/__init__.py` | 导出 `load_data`、`write_data`、`load_benchmark` |
| `utils/data_standardize.py` | MAD、行业中性化、Z-score |
| `utils/FactorTest.py` | 旧基线 IC、分组等单因子检验 |
| `utils/stockselection.py` | 根据 TopN 索引生成 0/1 权重矩阵 |
| `utils/utils.py` | 净值、收益、漂移换手、交易费用和绩效 |
| `utils/report_plots.py` | 旧优化器报告图公共函数 |
| `utils/__init__.py` | 工具包入口 |
| `baseline/factor_lib/matrices.py` | 日频矩阵、复权口径、vwap、月末日期、基准矩阵 |
| `baseline/factor_lib/runner.py` | 四家族逐因子计算、月末采样、NPZ 读写 |
| `baseline/factor_lib/ops.py` | 因子运算与清洗算子 |
| `baseline/factor_lib/alpha101.py` | Alpha101 全集计算 |
| `baseline/factor_lib/alpha158.py` | Alpha158 计算 |
| `baseline/factor_lib/tsinghua.py` | 清华 22 因子计算 |
| `baseline/factor_lib/alpha191pkg/alpha191_formulas.py` | Alpha191 公式引擎 |
| `baseline/factor_lib/alpha191pkg/alpha_compute.py` | Alpha191 底层计算 |
| `baseline/factor_lib/alpha191pkg/alpha_formulas_utils.py` | Alpha191 公式辅助函数 |
| `baseline/factor_lib/__init__.py`、`baseline/factor_lib/alpha191pkg/__init__.py` | 包导入入口 |

---

## 12. 仓库外的相关代码包与非策略步骤

本文主体覆盖 `a-share-multifactor-strategy/` 仓库。工作区里还有几处代码，用途不同，这里集中说明，避免被误当成主流程的一部分。

### 12.1 `../期末报告/code/`：期末数据代码包（数据准备的另一条路径）

这是主仓外的一份**独立数据代码包**，只负责数据下载与宽表转换，不包含因子、回测或优化器。它与主仓 `scripts/` 的 00/01/01a/01b/02/02a/02b/03 基本对应，但多出两个主仓没有的脚本：

| 文件 | 位置 | 用途 | 是否主流程必跑 |
| --- | --- | --- | --- |
| `01c_fill_from_sse.py` | `../期末报告/code/01c_fill_from_sse.py` | 以同学提供的 `data/sse_daily/sse_daily/{code}.csv`（全市场 13 字段 OHLCV）为行情基础，只补齐缺失的 5 个字段：`peTTM/pbMRQ`、`backAdjustFactor`、`totalShare/liqaShare`。比从零下载快约一半，时间裁剪到 2015-01-01～2025-12-31。产物与 `01_download_a_share.py` 字段完全一致，可混用、可断点续传。 | 否；仅当你有这份同学数据、想加速下载时作为 `01` 的替代 |
| `04_course_reference_etl.py` | `../期末报告/code/04_course_reference_etl.py` | 课程实验 `etl_sz.py` 的备份参考。README 明确标注“一般不用跑”。 | 否；仅作对照存档 |

该代码包的三条数据路线（详见 [`../期末报告/code/README.md`](../../期末报告/code/README.md)）：

- **路线 A（有同学 OHLCV，推荐）：**`03` → `01c_fill_from_sse.py` → `02`
- **路线 B（从零完全复现）：**`03` → `01_download_a_share.py` → `02`
- **路线 C（挂机续传）：**`00_auto_resume_download.py` → `02`

无论走哪条，最终 `data/raw/` 的 18 字段长表与主仓 `scripts/01` 的产物口径一致，后续都交给主仓的因子与回测管线。因此本文主流程的 `01_download_a_share.py` 可以被路线 A 的 `01c_fill_from_sse.py` 替换，但替换后仍需回到主仓执行 `02`（或用该代码包的 `02`，结果等价）及之后所有步骤。

### 12.2 `因子库/`、`quant-main/`：参考代码，非本策略执行步骤

| 目录 | 内容 | 与本文的关系 |
| --- | --- | --- |
| `../因子库/` | `alpha158_formulas.py`、`alpha191_formulas.py`、`WorldQuant_alpha101_code-master/` 等因子公式原始参考 | 是主仓 `baseline/factor_lib/` 复现 Alpha158/191/101 时的公式来源，不单独运行 |
| `../quant-main/quant-main/` | 课程框架：`lec01`～`lec03`、`lab01_review`、`lab04`～`lab06`、`utils/`、`data_io/` | 课程教学代码，主仓部分工具（`utils/`、`data_io/`）由此演化而来，但不是当前策略的执行入口 |

`../课程实验/code/` 的基线脚本已纳入第 9 节；这里仅说明剩余的纯参考目录。这些目录不需要出现在当前主策略的执行顺序里；主仓已包含主策略实际运行所需的全部代码。

### 12.3 `生成PDF.bat`：文档 PDF 生成（非策略步骤）

仓库根目录的 `生成PDF.bat` 调用 `.trae/skills/md-latex-to-pdf/scripts/build_pdf.py`，把 `docs/strategy.md` 渲染成 `docs/strategy.pdf`。它是**报告交付动作**，与策略数据、因子、回测无关；运行它不改变任何策略结果，也不依赖 `results/` 下的回测输出。

```powershell
生成PDF.bat
```

需要本机安装 Edge（用于公式渲染）。若只需 Markdown，不需要执行此步骤。

## 13. 最终核对顺序与常见跳步错误

### 13.1 从零复现当前主策略的命令总表

```powershell
# 1) 环境与原始数据
python -m pip install -r requirements.txt
python -m pip install statsmodels openpyxl
python scripts/03_download_index_aux.py
python scripts/01_download_a_share.py 2 0.5
python scripts/02_pivot_to_wide.py
# 此处确认数据包中的 data/benchmark.csv 存在且覆盖 2015–2025

# 2) 470 → 40；单因子 Top30 为可选对比
python baseline/factor_screen.py
python baseline/factor_screen.py --backtest-only

# 3) 只有缺少 results/ff3/ff3_factors.csv 时才执行下面四条
python baseline/rolling_top_weighted.py
python baseline/optimizer1_heuristic.py
python baseline/optimizer2_weights.py
python baseline/ff3_regression.py

# 4) 当前主策略与全部核心比较
python baseline/main_strategy_a.py

# 5) 当前主策略后分析
python baseline/attribution_main.py
python baseline/capacity_analysis.py
```

若因子 NPZ、初筛表和 FF3 都已存在，使用 0.2 节的三条最短主线即可。

### 13.2 运行后按这个顺序验收

1. `data/raw/` 有个股长表，沪深宽表与辅助文件完整；
2. `data/benchmark.csv` 存在且是中证 500，而不是误把 `csi500_daily.csv` 当成读取路径；
3. `results/factor_pool/` 有四个家族 NPZ 和 `meta.npz`；
4. `factor_summary.csv` 覆盖 470 个候选，`screen_pass.csv` 为 40 个；
5. 若运行单因子对照，`results/single_factor/summary.csv` 存在；
6. `results/ff3/ff3_factors.csv` 日期与主回测样本外月份可对齐；
7. `main_strategy` 下 K 曲线、TopN 曲线、最终比较、月收益和主持仓均已生成；
8. `final_compare.csv` 同时包含固定因子、滚动因子、沪深 300、中证 500；
9. 主持仓四因子为 `a101_040/a101_088/alpha_097/a158_cord20`，配置为 IVar Top100；
10. 归因和容量脚本读取的是 `holdings_main.xlsx`，不要误用旧 GMVP Top10 持仓；
11. XGBoost 只写入附录目录和合并图，不覆盖主策略；
12. 若做 2026 更新，必须按 04→05→06→07，不可先重算因子再合并宽表。

### 13.3 最常见的顺序错误

- **只跑主入口却缺 FF3：**先按第 4 节准备 `ff3_factors.csv`。
- **为了重建 FF3 直接跑 `ff3_regression.py`：**先生成它强制读取的三条旧策略输入。
- **03 跑完就认为双基准齐全：**还需检查 `data/benchmark.csv`。
- **01 和 01a/01b 全部重复执行：**分市场入口是替代方案，不是额外必跑步骤。
- **改数据后直接主回测：**若宽表改变，应先重算因子 NPZ，并重新核对初筛表；仅 `--force` 才强制重算已有家族。
- **把全样本初筛当成纯样本外选因子：**470→40 使用全样本阈值，固定/滚动优化器再使用各自训练窗；解读结果时不能省略这一口径。
- **把旧 `final_pipeline.py`、`final_report.py` 当最终入口：**当前最终主入口是 `baseline/main_strategy_a.py`。
- **把旧 Top10/Top30 审计结论直接套到当前 Top100：**旧审计脚本有固定旧路径；当前结果应以主策略输出、主归因和容量分析为准。
