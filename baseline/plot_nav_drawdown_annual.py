# -*- coding: utf-8 -*-
"""绘制主策略净值、回撤、相对净值与年度收益/超额图。

输入：results/main_strategy/monthly_pnl.csv（已完成的月末回测结果）
输出：results/main_strategy/nav_drawdown_annual.png / _en.png
      results/main_strategy/annual_returns_excess.csv

相对净值 = 策略累计净值 / 基准累计净值，大于 1 表示策略累计跑赢。
年度超额 = 策略年度收益 - 基准年度收益，单位为百分点。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "main_strategy" / "monthly_pnl.csv"
OUT = ROOT / "results" / "main_strategy"
STRATEGY = "固定因子(主策略)"
BENCHMARKS = ["沪深300", "中证500"]
COLORS = {STRATEGY: "#c00000", "沪深300": "#1f4e79", "中证500": "#2e8b57"}
REL_COLORS = {"沪深300": "#8064a2", "中证500": "#e07b39"}

TEXT = {
    "cn": {
        "title": "主策略回测表现：2020年1月—2025年12月",
        "strategy": "主策略",
        "relative": "相对净值",
        "nav": "累计净值",
        "relative_nav": "相对净值（右轴）",
        "drawdown": "回撤",
        "annual": "年度收益",
        "excess": "年度超额收益",
        "excess_label": "超额",
        "metrics": ("累计收益 {cum:.2f}%    年化收益 {ann:.2f}%    年化波动 {vol:.2f}%\n"
                    "夏普比率 {sharpe:.3f}    最大回撤 {dd:.2f}%    "
                    "年化超额：沪深300 {e300:+.2f}pp / 中证500 {e500:+.2f}pp"),
        "note": "注：月末数据、单边千二费率；相对净值大于1表示累计跑赢；年度超额为收益差（pp）。"
                "2020-01-23为初始基准日，首期收益截至2020-02-28；2020年年度收益覆盖11个收益期。",
    },
    "en": {
        "title": "Main Strategy Backtest: Jan 2020 – Dec 2025",
        "strategy": "Strategy",
        "relative": "Relative NAV",
        "nav": "Cumulative NAV",
        "relative_nav": "Relative NAV (right)",
        "drawdown": "Drawdown",
        "annual": "Annual Return",
        "excess": "Annual Excess Return",
        "excess_label": "Excess",
        "metrics": ("Cumulative {cum:.2f}%    Annualized {ann:.2f}%    Volatility {vol:.2f}%\n"
                    "Sharpe {sharpe:.3f}    Max drawdown {dd:.2f}%    "
                    "Annualized excess: CSI 300 {e300:+.2f}pp / CSI 500 {e500:+.2f}pp"),
        "note": "Month-end data, 0.2% one-way fee; relative NAV >1 means cumulative outperformance; annual excess is in pp. "
                "2020-01-23 is the initialization date; the first return ends on 2020-02-28, so 2020 covers 11 return periods.",
    },
}
NAMES_EN = {STRATEGY: "Strategy", "沪深300": "CSI 300", "中证500": "CSI 500"}


def annualized(r):
    return (1 + r).prod() ** (12 / len(r)) - 1


def render(df, annual, lang):
    t = TEXT[lang]
    dates = df["日期"]
    ret = df[[STRATEGY] + BENCHMARKS].fillna(0.0)
    nav = (1 + ret).cumprod()
    dd = nav / nav.cummax() - 1
    relative = {b: nav[STRATEGY] / nav[b] for b in BENCHMARKS}

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(18, 10.5), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, width_ratios=[2.15, 1], height_ratios=[2.25, 1],
                  hspace=0.36, wspace=0.22,
                  left=0.055, right=0.96, top=0.82, bottom=0.105)
    ax_nav = fig.add_subplot(gs[0, 0])
    ax_dd = fig.add_subplot(gs[1, 0], sharex=ax_nav)
    ax_ann = fig.add_subplot(gs[0, 1])
    ax_exc = fig.add_subplot(gs[1, 1])

    for col in [STRATEGY] + BENCHMARKS:
        label = t["strategy"] if col == STRATEGY else (col if lang == "cn" else NAMES_EN[col])
        ax_nav.plot(dates, nav[col], lw=2.2 if col == STRATEGY else 1.65,
                    color=COLORS[col], label=label)
    ax_rel = ax_nav.twinx()
    for b in BENCHMARKS:
        label = f"{t['relative']} vs {b if lang == 'cn' else NAMES_EN[b]}"
        ax_rel.plot(dates, relative[b], lw=1.6, ls="--", color=REL_COLORS[b], label=label)
    ax_rel.axhline(1, color="#888888", lw=0.8, ls=":")
    ax_rel.set_ylabel(t["relative_nav"], fontsize=10)
    ax_nav.set_ylabel(t["nav"], fontsize=11)
    ax_nav.grid(alpha=0.22)
    ax_nav.tick_params(labelbottom=False)
    handles1, labels1 = ax_nav.get_legend_handles_labels()
    handles2, labels2 = ax_rel.get_legend_handles_labels()
    ax_nav.legend(handles1 + handles2, labels1 + labels2, loc="upper left",
                  fontsize=9.5, ncol=2, frameon=False)

    for col in [STRATEGY] + BENCHMARKS:
        label = t["strategy"] if col == STRATEGY else (col if lang == "cn" else NAMES_EN[col])
        ax_dd.plot(dates, dd[col], lw=1.35, color=COLORS[col], label=label)
    ax_dd.fill_between(dates, dd[STRATEGY], 0, color=COLORS[STRATEGY], alpha=0.14)
    ax_dd.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax_dd.set_ylabel(t["drawdown"], fontsize=11)
    ax_dd.grid(alpha=0.22)
    ax_dd.legend(loc="lower left", fontsize=9, ncol=3, frameon=False)

    years = annual.index.to_numpy()
    x = np.arange(len(years))
    width = 0.25
    for i, col in enumerate([STRATEGY] + BENCHMARKS):
        values = annual[col].to_numpy()
        label = t["strategy"] if col == STRATEGY else (col if lang == "cn" else NAMES_EN[col])
        bars = ax_ann.bar(x + (i - 1) * width, values, width, color=COLORS[col], label=label)
        for bar, v in zip(bars, values):
            ax_ann.text(bar.get_x() + bar.get_width() / 2,
                        v + (0.012 if v >= 0 else -0.022), f"{v * 100:.1f}",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    ax_ann.axhline(0, color="#555555", lw=0.8)
    ax_ann.set_xticks(x, years)
    ax_ann.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax_ann.set_title(t["annual"], fontsize=13, fontweight="bold")
    ax_ann.grid(axis="y", alpha=0.22)
    ax_ann.legend(fontsize=9, ncol=3, loc="upper center", frameon=False)
    ax_ann.set_ylim(min(-0.28, annual.min().min() - 0.09), annual.max().max() + 0.17)

    width = 0.34
    for i, b in enumerate(BENCHMARKS):
        col = f"excess_{b}"
        values = annual[col].to_numpy()
        label = f"{t['excess_label']} vs {b if lang == 'cn' else NAMES_EN[b]}"
        bars = ax_exc.bar(x + (i - 0.5) * width, values, width,
                          color=REL_COLORS[b], label=label)
        for bar, v in zip(bars, values):
            ax_exc.text(bar.get_x() + bar.get_width() / 2,
                        v + (0.008 if v >= 0 else -0.012), f"{v * 100:+.1f}",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
    ax_exc.axhline(0, color="#555555", lw=0.8)
    ax_exc.set_xticks(x, years)
    ax_exc.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax_exc.set_title(t["excess"], fontsize=13, fontweight="bold")
    ax_exc.grid(axis="y", alpha=0.22)
    ax_exc.legend(fontsize=9, loc="upper center", frameon=False)
    ax_exc.set_ylim(annual[[f"excess_{b}" for b in BENCHMARKS]].min().min() - 0.09,
                    annual[[f"excess_{b}" for b in BENCHMARKS]].max().max() + 0.16)

    r = df[STRATEGY].dropna()
    metrics = {
        "cum": ((1 + r).prod() - 1) * 100,
        "ann": annualized(r) * 100,
        "vol": r.std(ddof=1) * np.sqrt(12) * 100,
        "sharpe": annualized(r) / (r.std(ddof=1) * np.sqrt(12)),
        "dd": dd[STRATEGY].min() * 100,
        "e300": (annualized(r) - annualized(df["沪深300"].dropna())) * 100,
        "e500": (annualized(r) - annualized(df["中证500"].dropna())) * 100,
    }
    fig.suptitle(t["title"], x=0.055, y=0.965, ha="left", fontsize=22,
                 fontweight="bold", color="#1f3864")
    fig.text(0.055, 0.895, t["metrics"].format(**metrics), ha="left", va="center",
             fontsize=11.5, color="#333333", linespacing=1.6)
    fig.text(0.055, 0.035, t["note"], ha="left", fontsize=9.5, color="#666666")

    path = OUT / ("nav_drawdown_annual.png" if lang == "cn" else "nav_drawdown_annual_en.png")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"saved: {path}")


def main():
    df = pd.read_csv(DATA)
    df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values("日期").reset_index(drop=True)
    df["year"] = df["日期"].dt.year
    annual = df.groupby("year")[[STRATEGY] + BENCHMARKS].apply(
        lambda x: (1 + x.fillna(0.0)).prod() - 1)
    for b in BENCHMARKS:
        annual[f"excess_{b}"] = annual[STRATEGY] - annual[b]
    annual.to_csv(OUT / "annual_returns_excess.csv", encoding="utf-8-sig")
    render(df, annual, "cn")
    render(df, annual, "en")
    print(f"saved: {OUT / 'annual_returns_excess.csv'}")


if __name__ == "__main__":
    main()
