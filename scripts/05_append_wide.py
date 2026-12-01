# -*- coding: utf-8 -*-
"""把 data/raw_incr/ 的增量长表合并进 data/*.csv 宽表，并更新辅助数据。

处理：
  - 行情宽表（open/high/low/close/vol/amount/turnover_rate/is_st/
    adj_factor/pe/pb）：现有 2015-2025 行 + raw_incr 新行，去重取新，
    列取并集（缺失新股以 NaN 补齐历史）。
  - 派生 adj_close = close × adj_factor；total_mv / circ_mv 用最近一期
    股本前向填充（不下载股本，见 04 脚本说明）。
  - 辅助：csi300_daily / benchmark(中证500) / trade_calendar 追加 2026；
    sse_stock_basic / stk_company_info 刷新到最新。

用法：python 05_append_wide.py
"""
import sys
import time
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _baostock_common import to_frame, _call  # noqa: E402
from _pivot_common import norm_code  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
DATA = PKG / "data"
RAW = PKG / "data" / "raw_incr"

NEW_END = "2026-11-30"

# 长表字段 -> 宽表文件名前缀（与 _pivot_common.FIELD_MAP 一致）
FIELD_MAP = [
    ("open", "open"),
    ("high", "high"),
    ("low", "low"),
    ("close", "close"),
    ("volume", "vol"),
    ("amount", "amount"),
    ("turn", "turnover_rate"),
    ("isST", "is_st"),
    ("backAdjustFactor", "adj_factor"),
    ("peTTM", "pe_ttm"),
    ("pbMRQ", "pb"),
]


def load_raw_incr() -> pd.DataFrame:
    files = sorted(RAW.glob("*.csv"))
    if not files:
        raise RuntimeError(f"{RAW} 下没有文件，请先跑 04_download_incremental.py")
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, dtype={"code": str})
            if not df.empty:
                frames.append(df)
        except Exception as e:
            print(f"  跳过 {f.name}: {e}")
    long_df = pd.concat(frames, ignore_index=True)
    long_df = long_df.dropna(subset=["code", "date"])
    long_df["date"] = pd.to_datetime(long_df["date"], format="%Y-%m-%d", errors="coerce")
    long_df = long_df.dropna(subset=["date"])
    long_df["code"] = long_df["code"].map(norm_code)
    return long_df


def merge_field(long_df: pd.DataFrame, field: str, prefix: str):
    """把单个字段并入沪深两张宽表。"""
    for market in ("sh", "sz"):
        suffix = market.upper()
        sub = long_df[long_df["code"].str.endswith("." + suffix)]
        if sub.empty:
            continue
        new = sub.pivot(index="date", columns="code", values=field).sort_index()
        new = new.apply(pd.to_numeric, errors="coerce")
        new.index.name = "date"

        out = DATA / f"{prefix}_{market}.csv"
        if out.exists():
            old = pd.read_csv(out, index_col=0, parse_dates=True)
            old = old.apply(pd.to_numeric, errors="coerce")
            # 按日期×股票单元格合并：新数据非空值覆盖旧值，其余保留旧值。
            # 不能按整行去重，否则少数股票的全历史增量会清空同日其他股票。
            combined = new.combine_first(old).sort_index()
            combined = combined[sorted(combined.columns)]
        else:
            combined = new[sorted(new.columns)]
        combined.to_csv(out, encoding="utf-8")
        print(f"  {out.name}: {combined.shape}  (max {combined.index.max().date()})")


def merge_derived(long_df: pd.DataFrame):
    """重算 adj_close / total_mv / circ_mv。"""
    close = pd.read_csv(DATA / "close_sh.csv", index_col=0, parse_dates=True)
    adj = pd.read_csv(DATA / "adj_factor_sh.csv", index_col=0, parse_dates=True)
    adj_close = close * adj
    adj_close.to_csv(DATA / "adj_close_sh.csv", encoding="utf-8")
    print(f"  adj_close_sh.csv: {adj_close.shape}")

    # total_mv / circ_mv：只向后追加新日期，绝不重算或覆盖已有历史。
    # 原实现用「最后一行股本」反推全历史，一旦新数据缺市值，会把历史整列写成空。
    for mv_field in ("total_mv", "circ_mv"):
        for market in ("sh", "sz"):
            cp = DATA / f"close_{market}.csv"
            mp = DATA / f"{mv_field}_{market}.csv"
            if not cp.exists() or not mp.exists():
                continue
            c = pd.read_csv(cp, index_col=0, parse_dates=True)
            c = c.apply(pd.to_numeric, errors="coerce")
            m = pd.read_csv(mp, index_col=0, parse_dates=True).apply(
                pd.to_numeric, errors="coerce")
            last_date = m.index.max()

            # 每股股本：取每只股票最后一个有效值（市值 / 价格）
            share = m.div(c.replace(0, np.nan))
            last_share = share.ffill().iloc[-1].reindex(c.columns)

            # 新增日期用最新股本外推；已有历史行原样保留
            new_dates = c.index[c.index > last_date]
            if len(new_dates) == 0:
                print(f"  {mp.name}: 无需追加（已到 {last_date.date()}）")
                continue
            add = c.loc[new_dates].mul(last_share, axis=1)
            add.index.name = "date"
            combined = pd.concat([m, add]).sort_index()
            combined = combined.loc[:, ~combined.columns.duplicated()]
            combined.to_csv(mp, encoding="utf-8")
            print(f"  {mp.name}: +{len(new_dates)} 行 "
                  f"(max {combined.index.max().date()})")


def update_index(code: str, fields: str, out_name: str, has_code_col: bool):
    """下载指数 2026 增量并追加到对应宽表/长表。"""
    rs = _call(lambda: to_frame(bs.query_history_k_data_plus(
        code, fields, start_date="2026-01-01", end_date=NEW_END,
        frequency="d",
    )))
    if rs.empty:
        print(f"  {out_name}: 无新数据")
        return
    rs["date"] = pd.to_datetime(rs["date"], format="%Y-%m-%d")
    out = DATA / out_name
    if out.exists():
        old = pd.read_csv(out)
        old["date"] = pd.to_datetime(old["date"])
        if not has_code_col:
            old = old[[c for c in old.columns]]
        combined = pd.concat([old, rs], axis=0, ignore_index=True)
        combined = combined.drop_duplicates(subset=["date"], keep="last")
        combined = combined.sort_values("date").reset_index(drop=True)
    else:
        combined = rs.sort_values("date").reset_index(drop=True)
    combined["date"] = combined["date"].dt.strftime("%Y-%m-%d")
    combined.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"  {out_name}: {combined.shape}  (max {combined['date'].max()})")


def update_aux():
    bs.login()
    try:
        print("[辅助] 沪深300 指数...")
        update_index("sh.000300",
                     "date,code,open,high,low,close,preclose,volume,amount",
                     "csi300_daily.csv", has_code_col=True)
        print("[辅助] 中证500 指数 (benchmark)...")
        update_index("sh.000905",
                     "date,open,high,low,close,volume,amount",
                     "benchmark.csv", has_code_col=False)
        print("[辅助] 交易日历...")
        cal = to_frame(bs.query_trade_dates(start_date="2026-01-01",
                                            end_date=NEW_END))
        cal["calendar_date"] = pd.to_datetime(cal["calendar_date"])
        out = DATA / "trade_calendar.csv"
        old = pd.read_csv(out)
        old["calendar_date"] = pd.to_datetime(old["calendar_date"])
        combined = pd.concat([old, cal], ignore_index=True).drop_duplicates(
            subset=["calendar_date"], keep="last").sort_values("calendar_date")
        combined["calendar_date"] = combined["calendar_date"].dt.strftime("%Y-%m-%d")
        combined.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  trade_calendar.csv: {combined.shape}")

        print("[辅助] 行业分类...")
        ind = to_frame(bs.query_stock_industry())
        ind.to_csv(DATA / "stk_company_info.csv", index=False, encoding="utf-8-sig")
        print(f"  stk_company_info.csv: {ind.shape}")

        print("[辅助] 股票基本资料...")
        basic = to_frame(bs.query_stock_basic())
        mask = (basic["type"] == "1") & (
            basic["code"].str.startswith("sh.6") | basic["code"].str.startswith("sz."))
        basic = basic.loc[mask].reset_index(drop=True)
        basic.to_csv(DATA / "sse_stock_basic.csv", index=False, encoding="utf-8-sig")
        print(f"  sse_stock_basic.csv: {basic.shape}")
    finally:
        bs.logout()


def main():
    t0 = time.time()
    print(f"[1/3] 读入 {RAW} 长表...")
    long_df = load_raw_incr()
    print(f"  共 {len(long_df):,} 行，{long_df['code'].nunique()} 只，"
          f"日期 {long_df['date'].min().date()} ~ {long_df['date'].max().date()}")

    print("[2/3] 并入宽表...")
    for field, prefix in FIELD_MAP:
        if field not in long_df.columns:
            print(f"  跳过 {prefix}（长表无 {field} 列）")
            continue
        merge_field(long_df, field, prefix)
    merge_derived(long_df)

    print("[3/3] 更新辅助数据...")
    update_aux()

    print(f"\n全部完成，用时 {time.time()-t0:.0f}s。数据终点：{NEW_END}")


if __name__ == "__main__":
    main()
