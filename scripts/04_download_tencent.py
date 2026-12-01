# -*- coding: utf-8 -*-
"""腾讯财经源增量下载：把沪深宽表股票行情从 2025-12-31 延伸到 NEW_END。

绕过 Baostock 限流，用 web.ifzq.gtimg.cn 拉不复权 + 后复权日线：
- 不复权：open/high/low/close/volume(手) × 100 → 股数
- 后复权：用于推算 adj_factor，在 2025-12-31 处用 baostock 已有值校准
- amount：volume(shares) × close 近似（rank 型因子对近似不敏感）
- turnover_rate / is_st / pe / pb：从 2025-12-31 前值前填充（合并阶段处理）

每只股票仅 2 次 API 调用（不复权 + 后复权），anchor 校准直接从返回结果里取。
默认 2 进程 + 每只 0.15s 间隔，避免触发腾讯 WAF。

用法：python 04_download_tencent.py             # 默认 2 进程
      python 04_download_tencent.py 1            # 1 进程（最稳但慢）
      python 04_download_tencent.py 3            # 3 进程（稍快，有风险）
"""
import sys
import time
import os
import multiprocessing as mp
from pathlib import Path

# 清除沙箱代理
for _k in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
           "ALL_PROXY", "all_proxy"]:
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"

import numpy as np
import pandas as pd
import requests

PKG = Path(__file__).resolve().parents[1]
RAW = PKG / "data" / "raw_incr"
RAW.mkdir(parents=True, exist_ok=True)

NEW_START = "2026-01-01"
NEW_END = "2026-11-30"

# 重要缺失大盘股（宽表里没有，需要从 2015-01-01 补全历史）
IMPORTANT_MISSING_BAO = ["sh.600036", "sh.600028", "sh.600030", "sh.600031"]

HEADERS = {"User-Agent": "Mozilla/5.0",
           "Referer": "https://finance.qq.com/",
           "Accept": "*/*",
           "Accept-Language": "zh-CN,zh;q=0.9"}

# 腾讯 WAF 可能对 ip 短时间大量请求触发 501，加退避重试
MAX_RETRY = 3
RETRY_BACKOFF = [2, 5, 10]  # 秒


def bao_to_tencent(bao_code: str) -> str:
    market, num = bao_code.split(".")
    return market + num


def bao_to_wide(bao_code: str) -> str:
    market, num = bao_code.split(".")
    return f"{num}.{market.upper()}"


def existing_universe() -> set:
    cols = set()
    for m in ("sh", "sz"):
        p = PKG / "data" / f"close_{m}.csv"
        if p.exists():
            cols.update(pd.read_csv(p, nrows=0).columns[1:])
    return cols


def load_bao_adj_20251231() -> dict:
    result = {}
    for m in ("sh", "sz"):
        p = PKG / "data" / f"adj_factor_{m}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        if "2025-12-31" not in df.index.strftime("%Y-%m-%d"):
            continue
        row = df.loc["2025-12-31"]
        for col, val in row.items():
            if pd.notna(val):
                result[col] = float(val)
    return result


def _get_with_retry(session, url, retries=MAX_RETRY):
    """带退避重试的 requests.get。"""
    for attempt in range(retries):
        try:
            resp = session.get(url, headers=HEADERS, timeout=20)
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    return data, None
                except Exception:
                    return None, f"JSON parse error, body={resp.text[:80]}"
            elif resp.status_code in (501, 403, 429):
                # WAF 触发
                wait = RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)]
                time.sleep(wait)
                continue
            else:
                return None, f"HTTP {resp.status_code}"
        except requests.exceptions.Timeout:
            time.sleep(RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)])
            continue
        except Exception as e:
            return None, str(e)
    return None, f"failed after {retries} retries"


def _parse_kline_rows(raw_rows: list):
    """腾讯返回的 day 数组可能 6 列或 7 列，动态解析前 6 列。

    标准 6 列：[date, open, close, high, low, volume]
    """
    if not raw_rows:
        return pd.DataFrame()
    # 取前 6 列，不管后面有没有 amount 等额外列
    trimmed = [row[:6] for row in raw_rows]
    cols = ["date", "open", "close", "high", "low", "volume"]
    df = pd.DataFrame(trimmed, columns=cols)
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "close"]).reset_index(drop=True)
    return df


def download_one(bao_code: str, bao_adj_baseline: dict):
    """下载单只股票 2026 增量。返回 (状态, 行数, 错误)。"""
    out_path = RAW / f"{bao_code}.csv"

    # 断点续传
    if out_path.exists():
        try:
            d = pd.read_csv(out_path, usecols=["date"])
            if d["date"].max() >= NEW_END:
                return "skipped (already latest)", len(d), None
        except Exception:
            pass

    tencent_code = bao_to_tencent(bao_code)
    wide_code = bao_to_wide(bao_code)

    session = requests.Session()

    # 不复权：覆盖 2025-12-01 ~ 2026-11-30（含 anchor 基准）
    url_raw = (f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
               f"?param={tencent_code},day,2025-12-01,{NEW_END},640,")
    data_raw, err = _get_with_retry(session, url_raw)
    if err:
        return None, 0, f"raw fetch failed: {err}"

    day_raw = data_raw.get("data", {}).get(tencent_code, {}).get("day", [])
    if not day_raw:
        return None, 0, "empty raw data"

    # 后复权：同样覆盖 2025-12-01 ~ 2026-11-30
    url_hfq = (f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
               f"?param={tencent_code},day,2025-12-01,{NEW_END},640,hfq")
    data_hfq, err = _get_with_retry(session, url_hfq)
    if err:
        return None, 0, f"hfq fetch failed: {err}"

    day_hfq = data_hfq.get("data", {}).get(tencent_code, {}).get("hfqday", [])

    # ── 解析不复权 ──
    df_raw = _parse_kline_rows(day_raw)
    if df_raw.empty:
        return None, 0, "empty raw after parse"
    df_raw["volume"] = df_raw["volume"] * 100  # 手 → 股

    # ── 解析后复权 ──
    df_hfq = _parse_kline_rows(day_hfq)

    # ── adj_factor 校准：在 2025-12-31 处用 baostock 值 ──
    bao_base = bao_adj_baseline.get(wide_code)
    final_adj_col = None

    if not df_hfq.empty and bao_base is not None:
        # anchor 校准基准：从 12 月数据里取 12-31 或最接近的
        anchor_candidates_raw = df_raw[df_raw["date"].dt.month == 12]
        anchor_candidates_hfq = df_hfq[df_hfq["date"].dt.month == 12]
        anchor_date = pd.Timestamp("2025-12-31")

        # 找 12-31 或 12 月最后一个交易日
        if anchor_date in anchor_candidates_raw["date"].values and \
           anchor_date in anchor_candidates_hfq["date"].values:
            raw_close_anchor = anchor_candidates_raw.loc[
                anchor_candidates_raw["date"] == anchor_date, "close"].iloc[0]
            hfq_close_anchor = anchor_candidates_hfq.loc[
                anchor_candidates_hfq["date"] == anchor_date, "close"].iloc[0]
        else:
            # 用 12 月最后一个交易日（两边都有）
            common_dates = set(anchor_candidates_raw["date"].dt.strftime("%Y-%m-%d")) & \
                           set(anchor_candidates_hfq["date"].dt.strftime("%Y-%m-%d"))
            if common_dates:
                last_date = max(pd.Timestamp(d) for d in common_dates)
                raw_close_anchor = anchor_candidates_raw.loc[
                    anchor_candidates_raw["date"] == last_date, "close"].iloc[0]
                hfq_close_anchor = anchor_candidates_hfq.loc[
                    anchor_candidates_hfq["date"] == last_date, "close"].iloc[0]
            else:
                raw_close_anchor = hfq_close_anchor = None

        if raw_close_anchor and hfq_close_anchor and raw_close_anchor > 0:
            tencent_adj_anchor = hfq_close_anchor / raw_close_anchor
            if tencent_adj_anchor > 0:
                scale = bao_base / tencent_adj_anchor
                # 对 2026 所有日期计算 tencent_adj 然后缩放
                df_hfq_2026 = df_hfq[df_hfq["date"] >= NEW_START].copy()
                merged = df_raw[df_raw["date"] >= NEW_START].merge(
                    df_hfq_2026[["date", "close"]].rename(columns={"close": "hfq_close"}),
                    on="date", how="left")
                merged["tencent_adj"] = merged["hfq_close"] / merged["close"]
                merged["backAdjustFactor"] = merged["tencent_adj"] * scale
                # 无 hfq 数据的行（比如停牌）用 bao_base 兜底
                merged["backAdjustFactor"] = merged["backAdjustFactor"].fillna(bao_base)
                final_adj_col = merged["backAdjustFactor"]

    if final_adj_col is None:
        # 兜底：直接用 bao_base 或 tencent_adj（无法校准时）
        bao_fallback = bao_adj_baseline.get(wide_code, 1.0)
        df_raw_2026 = df_raw[df_raw["date"] >= NEW_START].copy()
        if not df_hfq.empty:
            df_hfq_2026 = df_hfq[df_hfq["date"] >= NEW_START].copy()
            merged = df_raw_2026.merge(
                df_hfq_2026[["date", "close"]].rename(columns={"close": "hfq_close"}),
                on="date", how="left")
            merged["backAdjustFactor"] = (merged["hfq_close"] / merged["close"]).fillna(bao_fallback)
        else:
            merged = df_raw_2026.copy()
            merged["backAdjustFactor"] = bao_fallback
        final_df = merged
    else:
        final_df = df_raw[df_raw["date"] >= NEW_START].copy()
        final_df = final_df.merge(
            pd.DataFrame({"date": merged["date"], "backAdjustFactor": final_adj_col}),
            on="date", how="left")

    if final_df.empty:
        return "empty (all 2025)", 0, None

    # amount 近似
    final_df["amount"] = final_df["volume"] * final_df["close"]

    # 其他字段
    final_df["turn"] = np.nan
    final_df["isST"] = 0
    final_df["tradestatus"] = 1
    final_df["code"] = bao_code
    final_df["preclose"] = np.nan
    final_df["pctChg"] = np.nan
    final_df["peTTM"] = np.nan
    final_df["pbMRQ"] = np.nan

    final_df = final_df.dropna(subset=["close"]).sort_values("date")
    final_df["date"] = final_df["date"].dt.strftime("%Y-%m-%d")

    cols_out = ["date", "code", "open", "high", "low", "close", "preclose",
                "volume", "amount", "turn", "tradestatus", "pctChg", "isST",
                "peTTM", "pbMRQ", "backAdjustFactor"]
    final_df[cols_out].to_csv(out_path, index=False, encoding="utf-8-sig")

    # 轻微节流，避免瞬间压垮 WAF
    time.sleep(0.05)
    return "ok", len(final_df), None


def _worker_task(args):
    bao_code, bao_adj_baseline = args
    try:
        status, n, err = download_one(bao_code, bao_adj_baseline)
        return bao_code, status, n, err
    except Exception as e:
        return bao_code, None, 0, str(e)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2

    uni = existing_universe()
    bao_adj = load_bao_adj_20251231()

    tasks = []
    for m in ("sh", "sz"):
        p = PKG / "data" / f"close_{m}.csv"
        if not p.exists():
            continue
        cols = pd.read_csv(p, nrows=0).columns[1:]
        market_prefix = "sh" if m == "sh" else "sz"
        for wide_code in cols:
            num, suf = wide_code.split(".")
            bao_code = f"{market_prefix}.{num}"
            tasks.append((bao_code, bao_adj))

    existing_bao_codes = {t[0] for t in tasks}
    for bc in IMPORTANT_MISSING_BAO:
        if bc not in existing_bao_codes:
            tasks.append((bc, bao_adj))

    print(f"待处理 {len(tasks)} 只，目标终点 {NEW_END}")
    print(f"  进程数 {workers}，腾讯财经源（带 WAF 退避重试）")
    print(f"  已加载 {len(bao_adj)} 只的 2025-12-31 adj_factor 校准基准")

    t0 = time.time()
    done = 0
    failed = []
    pool = mp.Pool(workers)
    try:
        for bao_code, status, n, err in pool.imap_unordered(_worker_task, tasks):
            done += 1
            el = time.time() - t0
            eta = el / done * (len(tasks) - done) if done > 0 else 0
            if err:
                failed.append((bao_code, err))
                print(f"[{done:>5}/{len(tasks)}] {bao_code}: FAIL - {err}")
            else:
                print(f"[{done:>5}/{len(tasks)}] {bao_code}: {status} ({n}行)"
                      f"  ({el/max(done,1):.2f}s/只, 剩余约 {eta/60:.0f}min)")
    finally:
        pool.terminate()
        pool.join()

    if failed:
        print(f"\n失败 {len(failed)} 只（重跑同一命令会自动续传）：")
        for c, m in failed[:20]:
            print(f"  {c}: {m}")
    print(f"\n本轮完成 {done} 只，用时 {time.time()-t0:.0f}s，输出 {RAW}")


if __name__ == "__main__":
    main()
