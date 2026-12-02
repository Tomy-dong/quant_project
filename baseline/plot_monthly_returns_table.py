# -*- coding: utf-8 -*-
"""生成 2020-2025 年月度回测收益表（中英文两个版本）。

输入为已保存的月度收益，不重新运行因子筛选或组合回测：
- results/main_strategy/monthly_pnl.csv

输出：
- results/main_strategy/monthly_returns_table.png
- results/main_strategy/monthly_returns_table_en.png

表格版式参照课程示例：每个年份下分沪深300、中证500、主策略三行，
列为 1-12 月与年度累计，末行为全区间累计收益。红色为上涨、蓝色为下跌，
颜色深浅随收益绝对值变化。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "main_strategy" / "monthly_pnl.csv"
OUT_CN = ROOT / "results" / "main_strategy" / "monthly_returns_table.png"
OUT_EN = ROOT / "results" / "main_strategy" / "monthly_returns_table_en.png"
OUT_STYLE = ROOT / "results" / "main_strategy" / "style_positioning.csv"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TEXT = {
    "cn": {
        "title": "数据回测表现：2020年1月-2025年12月",
        "year": "年份",
        "asset": "标的",
        "annual": "年度累计",
        "cum": "累计收益",
        "months": [f"{m}月" for m in range(1, 13)],
        "rows": [("沪深300", "沪深300"), ("中证500", "中证500"), ("固定因子(主策略)", "策略")],
        "note": "注：主策略为固定K=4因子+IVar风险权重+Top100持仓，单边千二费率。"
                "2020-01-23为初始基准日，仅用于净值归一；首期收益截至2020-02-28并记在2月，"
                "因此基准1月以-表示、策略为0.0%；2020年年度累计覆盖11个收益期。",
    },
    "en": {
        "title": "Backtest Performance: Jan 2020 - Dec 2025",
        "year": "Year",
        "asset": "Asset",
        "annual": "Annual",
        "cum": "Cumulative",
        "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        "rows": [("沪深300", "CSI 300"), ("中证500", "CSI 500"), ("固定因子(主策略)", "Strategy")],
        "note": "Strategy: fixed K=4 factors + IVar risk weighting + Top100, 0.2% one-way fee. "
                "2020-01-23 is the initialization date; the first return ends on 2020-02-28 and is reported in February. "
                "January is therefore '-' for benchmarks and 0.0% for the strategy; 2020 compounds 11 return periods.",
    },
}


def cell_color(value, vmax):
    """正值红色、负值蓝色，透明度随绝对值占最大波幅的比例递增。"""
    if pd.isna(value):
        return "#f2f2f2", "#595959"
    intensity = 0.12 + 0.55 * min(abs(value) / vmax, 1.0)
    if value >= 0:
        color = plt.cm.Reds(intensity + 0.15)
    else:
        color = plt.cm.Blues(intensity + 0.15)
    rgb = np.array(color[:3])
    text_color = "white" if rgb.mean() < 0.45 else "#1a1a1a"
    return color, text_color


def render(df, lang, path):
    t = TEXT[lang]
    df = df.copy()
    df["日期"] = pd.to_datetime(df["日期"])
    df["year"] = df["日期"].dt.year
    df["month"] = df["日期"].dt.month
    years = sorted(df["year"].unique())

    series = {key: df.pivot(index="year", columns="month", values=key)
              for key, _ in t["rows"]}

    def annual(key, year):
        r = series[key].loc[year].dropna()
        if key != "沪深300" and key != "中证500":
            r = r[r.index > 1] if year == years[0] else r
        return (1 + r).prod() - 1 if len(r) else np.nan

    n_rows = len(years) * len(t["rows"])
    n_cols = 14  # 12 个月 + 年份 + 标的，年度累计单列
    total_cols = n_cols + 1
    fig_w, fig_h = 17, 0.95 * n_rows + 2.8
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, total_cols)
    ax.set_ylim(-(n_rows * 0.85 + 3.3), 1.6)
    ax.axis("off")

    month_x0 = 2.0
    col_w = 1.0
    annual_w = 1.35

    def col_center(j):
        if j < 12:
            return month_x0 + j * col_w + col_w / 2
        return month_x0 + 12 * col_w + annual_w / 2

    def col_left(j):
        if j < 12:
            return month_x0 + j * col_w
        return month_x0 + 12 * col_w

    def col_width(j):
        return col_w if j < 12 else annual_w

    ax.set_xlim(0, month_x0 + 12 * col_w + annual_w)
    total_w = month_x0 + 12 * col_w + annual_w

    vmax = max(np.nanmax(np.abs(s.values)) for s in series.values())

    ax.text(total_w / 2, 1.15, t["title"], ha="center", va="center",
            fontsize=21, fontweight="bold", color="#1f3864")

    # 表头
    headers = [t["year"], t["asset"]] + t["months"] + [t["annual"]]
    for j, label in enumerate(headers):
        if j == 0:
            x, w = 0.0, 1.0
        elif j == 1:
            x, w = 1.0, 1.0
        else:
            x, w = col_left(j - 2), col_width(j - 2)
        ax.add_patch(Rectangle((x, 0), w, 0.85, facecolor="#1f3864",
                               edgecolor="white", lw=1.0))
        ax.text(x + w / 2, 0.425, label, ha="center", va="center",
                fontsize=12.5, color="white", fontweight="bold")

    # 每年三行：沪深300 / 中证500 / 策略
    y = -0.85
    row_h = 0.85
    for yi, year in enumerate(years):
        block_top = y
        for ri, (key, label) in enumerate(t["rows"]):
            for m in range(1, 13):
                v = series[key].loc[year].get(m, np.nan)
                if year == years[0] and m == 1 and key == "固定因子(主策略)":
                    v = 0.0
                fc, tc = cell_color(v, vmax)
                ax.add_patch(Rectangle((col_left(m - 1), y - row_h), col_width(m - 1), row_h,
                                       facecolor=fc, edgecolor="white", lw=0.8))
                txt = "-" if pd.isna(v) else f"{v * 100:.1f}%"
                ax.text(col_center(m - 1), y - row_h / 2, txt, ha="center", va="center",
                        fontsize=11, color=tc)

            av = annual(key, year)
            fc, tc = cell_color(av, max(vmax * 3, 0.3))
            ax.add_patch(Rectangle((col_left(12), y - row_h), annual_w, row_h,
                                   facecolor=fc, edgecolor="white", lw=0.8))
            ax.text(col_center(12), y - row_h / 2,
                    "-" if pd.isna(av) else f"{av * 100:.1f}%",
                    ha="center", va="center", fontsize=11.5, color=tc, fontweight="bold")

            ax.add_patch(Rectangle((1.0, y - row_h), 1.0, row_h,
                                   facecolor="#eef2f8", edgecolor="white", lw=0.8))
            ax.text(1.5, y - row_h / 2, label, ha="center", va="center",
                    fontsize=11.5, color="#1f3864",
                    fontweight="bold" if key == "固定因子(主策略)" else "normal")
            y -= row_h

        ax.add_patch(Rectangle((0.0, y), 1.0, row_h * len(t["rows"]),
                               facecolor="#d9e2f3", edgecolor="white", lw=1.0))
        ax.text(0.5, y + row_h * len(t["rows"]) / 2, f"{year}年" if lang == "cn" else str(year),
                ha="center", va="center", fontsize=13, fontweight="bold", color="#1f3864")
        ax.plot([0, total_w], [y, y], color="#1f3864", lw=1.4)

    # 全区间累计收益
    y -= 0.35
    ax.add_patch(Rectangle((0, y - row_h), 2.0, row_h, facecolor="#1f3864",
                           edgecolor="white", lw=1.0))
    ax.text(1.0, y - row_h / 2, t["cum"], ha="center", va="center",
            fontsize=12.5, color="white", fontweight="bold")

    order = ["中证500", "沪深300", "固定因子(主策略)"]
    seg_w = (total_w - 2.0) / len(order)
    for i, key in enumerate(order):
        label = dict(t["rows"])[key]
        sub = df[["日期", key]].dropna()
        if key == "固定因子(主策略)":
            sub = sub[sub["日期"] > pd.Timestamp(f"{years[0]}-01-31")]
        cum = (1 + sub[key]).prod() - 1
        x = 2.0 + i * seg_w
        ax.add_patch(Rectangle((x, y - row_h), seg_w, row_h, facecolor="#2e75b6",
                               edgecolor="white", lw=1.0))
        ax.text(x + seg_w / 2, y - row_h / 2, f"{label}   {cum * 100:.1f}%",
                ha="center", va="center", fontsize=13, color="white", fontweight="bold")

    ax.text(0, y - row_h - 0.45, t["note"], ha="left", va="top",
            fontsize=10, color="#595959")

    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved: {path}")


def style_metrics(df):
    """用共同月份估计基准 Beta 与条件收益捕获率。

    上涨/下跌捕获率分别为基准上涨、下跌月份内，策略与基准条件年化收益之比。
    """
    rows = []
    strategy = df["固定因子(主策略)"]
    for benchmark in ["沪深300", "中证500"]:
        valid = df[benchmark].notna()
        bench = df.loc[valid, benchmark]
        port = strategy.loc[valid]
        up = bench > 0
        down = bench < 0

        def annualized(x):
            return (1 + x).prod() ** (12 / len(x)) - 1

        rows.append({
            "benchmark": benchmark,
            "observations": len(bench),
            "up_months": int(up.sum()),
            "down_months": int(down.sum()),
            "beta": np.cov(port, bench, ddof=1)[0, 1] / np.var(bench, ddof=1),
            "correlation": np.corrcoef(port, bench)[0, 1],
            "up_capture": annualized(port[up]) / annualized(bench[up]),
            "down_capture": annualized(port[down]) / annualized(bench[down]),
            "down_month_win_rate": (port[down] > bench[down]).mean(),
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(DATA)
    render(df, "cn", OUT_CN)
    render(df, "en", OUT_EN)

    # 同步输出表格数据，便于核对与复用
    out = ROOT / "results" / "main_strategy" / "monthly_returns_table.csv"
    df2 = df.copy()
    df2["日期"] = pd.to_datetime(df2["日期"])
    df2["year"] = df2["日期"].dt.year
    df2["month"] = df2["日期"].dt.month
    df2.to_csv(out, index=False)
    print(f"saved: {out}")

    style_metrics(df).to_csv(OUT_STYLE, index=False, encoding="utf-8-sig")
    print(f"saved: {OUT_STYLE}")


if __name__ == "__main__":
    main()
