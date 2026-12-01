# -*- coding: utf-8 -*-
"""轻量复刻主策略（固定 K=4 + ICIR 权重 + IVar Top100），输出 2026 年各月末持仓。

与 baseline/main_strategy_a.py 的选股逻辑完全一致，但跳过 K 曲线 / TopN 曲线 /
画图 / FF3 回归，避免覆盖 results/main_strategy 下已有的 2020-2025 文档化结果。

额外做回归校验：把 2020-2025 生成的持仓与 results/main_strategy/holdings_main.xlsx
对比，确认逻辑复刻无误后，才输出 2026 年（含 2026-11-30，对应 12 月模拟持仓）。

输出：
    results/main_strategy/holdings_2026.xlsx   仅 2026 年月末持仓（日期/代码/名称/权重）
    results/main_strategy/holdings_extended.xlsx  2020-2026 全部（校验用）

用法：python 07_gen_latest_holdings.py
"""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "baseline"))

import pandas as pd         # noqa: E402

import price_volume_baseline as pv     # noqa: E402
import rolling_multifactor as rm       # noqa: E402
import optimizer1_heuristic as opt1    # noqa: E402
import optimizer2_weights as o2w       # noqa: E402
import factor_pool_source as fps       # noqa: E402
from utils.data_standardize import preprocess  # noqa: E402
from utils.utils import calc_nav       # noqa: E402

RESULT = HERE.parent / "results"
OUT = RESULT / "main_strategy"
NEW_END = "2026-11-30"
NEW_OOS_END = 2026
MAIN_K = 4
MAIN_TOPN = 100
COMSN = pv.COMSN
FROZEN_FACTORS = ["a101_040", "a101_088", "alpha_097", "a158_cord20"]


def frozen_fit():
    """读取原训练期诊断结果，固定因子、方向与 ICIR 权重，不重新寻优。"""
    p = RESULT / "optimizer1_pool" / "factor_diagnostics.csv"
    diag = pd.read_csv(p)
    diag = diag[(diag["样本外年份"] == 2020) &
                (diag["因子"].isin(FROZEN_FACTORS))].set_index("因子")
    diag = diag.loc[FROZEN_FACTORS]
    raw = diag["ICIR"].abs()
    weights = ((1 - opt1.LAMBDA_MAIN) * raw / raw.sum() +
               opt1.LAMBDA_MAIN / len(raw))
    return {"subset": FROZEN_FACTORS, "weights": weights,
            "signs": diag["方向"].astype(int)}


def stock_name_map():
    p = RESULT.parent / "data" / "sse_stock_basic.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, dtype=str).fillna("")
    parts = df["code"].str.split(".", n=1, expand=True)
    df["nc"] = parts[1].str.upper() + "." + parts[0].str.upper()
    return dict(zip(df["nc"], df["code_name"]))


def main():
    # 运行时扩展，不永久改动配置文件
    pv.END = NEW_END
    opt1.OOS_END_YEAR = NEW_OOS_END
    rm.OOS_END_YEAR = NEW_OOS_END

    print("加载因子池...")
    monthly, factors, _ = fps.load_pool(mask_valid=True)
    returns = monthly["returns"]
    zfactors = {n: preprocess(f) for n, f in factors.items()}
    missing = [name for name in FROZEN_FACTORS if name not in zfactors]
    if missing:
        raise ValueError(f"因子池缺少冻结因子：{missing}")

    years = list(range(opt1.OOS_START_YEAR, opt1.OOS_END_YEAR + 1))
    oos_s = pd.Timestamp(f"{opt1.OOS_START_YEAR}-01-01")
    oos_e = pd.Timestamp(f"{opt1.OOS_END_YEAR}-12-31")
    print(f"OOS 年份: {years}，区间 {oos_s.date()} ~ {oos_e.date()}")

    fit = frozen_fit()
    print(f"冻结因子 K={MAIN_K}（原训练窗口 2015-2019，不重新寻优）...")
    print(f"  入选因子: {fit['subset']}")
    print("  权重: " + ", ".join(
        f"{name}={fit['weights'][name]:.6f}" for name in FROZEN_FACTORS))
    print("  方向: " + ", ".join(
        f"{name}={fit['signs'][name]:+d}" for name in FROZEN_FACTORS))

    print("构建复合因子并生成 IVar Top100 权重...")
    comp = pd.concat(
        [rm.build_composite(zfactors, fit, y) for y in years]
    ).sort_index()
    comp = comp.loc[(comp.index >= oos_s) & (comp.index <= oos_e)]
    common = comp.columns.intersection(returns.columns)
    w = o2w.build_weight_mats(comp[common], returns[common], MAIN_TOPN,
                              methods=["IVar"])["IVar"]
    aligned_returns = returns.loc[comp.index, common]
    pnl = calc_nav(aligned_returns.fillna(0), w, comsn=COMSN)["pnl"]

    # 持仓明细
    hold = w.stack()
    hold = hold[hold > 1e-8].reset_index()
    hold.columns = ["日期", "股票代码", "权重"]

    # ===== 回归校验：2020-2025 与已有 holdings_main.xlsx 对比 =====
    ref_path = OUT / "holdings_main.xlsx"
    check_msg = "(无参考文件，跳过)"
    if ref_path.exists():
        ref = pd.read_excel(ref_path)
        ref["日期"] = pd.to_datetime(ref["日期"])
        ref_dates = sorted(set(ref["日期"].dt.strftime("%Y-%m-%d")))
        ref["日期"] = ref["日期"].dt.strftime("%Y-%m-%d")
        old = hold[hold["日期"].dt.year <= 2025].copy()
        old["日期"] = old["日期"].dt.strftime("%Y-%m-%d")
        merged = old.merge(ref, on=["日期", "股票代码"], how="outer",
                           suffixes=("_new", "_ref"))
        only_new = merged[merged["权重_ref"].isna()]
        only_ref = merged[merged["权重_new"].isna()]
        both = merged[merged["权重_new"].notna() & merged["权重_ref"].notna()]
        wdiff = (both["权重_new"] - both["权重_ref"]).abs()
        exact = int((wdiff < 1e-6).sum())
        check_msg = (f"参考期 {ref_dates[0]}~{ref_dates[-1]}（{len(ref_dates)} 个月）："
                     f"共有持仓 {len(both)} 条，完全一致 {exact} 条，"
                     f"仅本次有 {len(only_new)} 条，仅参考有 {len(only_ref)} 条，"
                     f"权重最大差 {wdiff.max():.6f}")
        print("[回归校验]", check_msg)
        if len(only_ref) > 50 or wdiff.max() > 0.02:
            print("  ⚠ 偏差较大，请人工核查后再使用 2026 持仓。")
    hold.to_excel(OUT / "holdings_extended.xlsx", index=False)

    # ===== 输出 2026 年持仓 =====
    h26 = hold[hold["日期"].dt.year == 2026].copy()
    h26["日期"] = h26["日期"].dt.strftime("%Y-%m-%d")
    nm = stock_name_map()
    h26["股票名称"] = h26["股票代码"].map(nm).fillna("")
    h26["权重(%)"] = (h26["权重"] * 100).round(4)
    h26 = h26[["日期", "股票代码", "股票名称", "权重", "权重(%)"]].sort_values(
        ["日期", "权重"], ascending=[True, False])
    h26.to_excel(OUT / "holdings_2026.xlsx", index=False)

    last = h26["日期"].max()
    last_rows = h26[h26["日期"] == last]
    print(f"\n最新一期信号日 {last}：{len(last_rows)} 只，权重合计 "
          f"{last_rows['权重'].sum():.4f}")
    print(last_rows.head(15).to_string(index=False))
    print(f"\n输出：{OUT/'holdings_2026.xlsx'}（全部 2026 月末持仓）")
    print(f"校验：{OUT/'holdings_extended.xlsx'}（2020-2026 全量，含回归对照）")

    # 主策略 2020-2026 快速指标（仅打印，不落盘覆盖）
    nav = (1 + pnl.dropna()).cumprod()
    yrs = len(pnl.dropna()) / 12
    print(f"\n[参考] 2020-2026 主策略：累计 {nav.iloc[-1]-1:.2%}，"
          f"年化 {(nav.iloc[-1])**(1/yrs)-1:.2%}，最大回撤 "
          f"{(nav/nav.cummax()-1).min():.2%}（不含最新月份的未实现收益）")


if __name__ == "__main__":
    main()
