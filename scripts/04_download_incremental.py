# -*- coding: utf-8 -*-
"""增量更新：把全市场行情从 2025-12-31 延伸到 NEW_END，并补齐历史缺失股票。

输出到 data/raw_incr/{code}.csv（每只一个长表，断点续传），
随后由 05_append_wide.py 合并进 data/*.csv 宽表。

字段：date, code, open, high, low, close, preclose, volume, amount,
      turn, tradestatus, pctChg, isST, peTTM, pbMRQ, backAdjustFactor

说明：不下载股本 totalShare。选股过滤（非 ST / 上市满 120 日 / 60 日 ADV
前 80%）与主策略选定的 4 个价量因子均不依赖市值；优化器一的规模暴露用
vol / turnover * close 自算流通市值。因此 total_mv 在合并阶段用旧值前填充
补齐即可，无需额外接口请求（降低 Baostock 封禁风险）。

用法：
    python 04_download_incremental.py          # 默认 2 进程
    python 04_download_incremental.py 2 0.3    # 2 进程 + 每只停 0.3s（更稳）
"""
import sys
import time
import atexit
import multiprocessing as mp
from pathlib import Path

import baostock as bs
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _baostock_common import to_frame, _call, BlacklistedError  # noqa: E402

PKG = Path(__file__).resolve().parents[1]          # 仓库根
RAW = PKG / "data" / "raw_incr"
RAW.mkdir(parents=True, exist_ok=True)

NEW_START = "2026-01-01"   # 已有股票只补这段增量
NEW_END = "2026-11-30"     # 2026 年 11 月最后一个交易日 → 12 月持仓信号
HIST_START = "2015-01-01"  # 缺失股票补全历史起点
FACTOR_START = "1990-01-01"

K_FIELDS = ("date,code,open,high,low,close,preclose,volume,amount,"
            "turn,tradestatus,pctChg,isST,peTTM,pbMRQ")


def existing_universe() -> set:
    """现有宽表里已有的股票代码（600000.SH 格式）。"""
    cols = set()
    for m in ("sh", "sz"):
        p = PKG / "data" / f"close_{m}.csv"
        if p.exists():
            cols.update(pd.read_csv(p, nrows=0).columns[1:])
    return cols


def norm_code(c: str) -> str:
    m, s = str(c).split(".")
    return f"{s}.{m.upper()}"


def get_stock_list() -> pd.DataFrame:
    bs.login()
    basic = to_frame(bs.query_stock_basic())
    bs.logout()
    mask = (basic["type"] == "1") & (
        basic["code"].str.startswith("sh.6") | basic["code"].str.startswith("sz.")
    )
    return basic.loc[mask].copy().reset_index(drop=True)


def download_one(code: str, start: str, ipo_date: str, out_date: str):
    out = RAW / f"{code}.csv"
    # 断点续传：已存在且覆盖到 NEW_END 则跳过
    if out.exists():
        try:
            d = pd.read_csv(out, usecols=["date"])
            if d["date"].max() >= NEW_END:
                return "skipped"
        except Exception:
            pass

    s = max(start, ipo_date) if ipo_date else start
    if out_date and out_date < s:
        return "empty (delisted before window)"

    # 1) 不复权日线
    price = _call(lambda: to_frame(bs.query_history_k_data_plus(
        code, K_FIELDS, start_date=s, end_date=NEW_END,
        frequency="d", adjustflag="3",
    )))
    if price.empty:
        return "empty (no data, maybe delisted)"
    price["date"] = pd.to_datetime(price["date"], format="%Y-%m-%d")

    # 2) 后复权因子（merge_asof 前向填充）
    factor = _call(lambda: to_frame(bs.query_adjust_factor(
        code=code, start_date=FACTOR_START, end_date=NEW_END,
    )))
    if factor.empty:
        price["backAdjustFactor"] = 1.0
    else:
        factor["dividOperateDate"] = pd.to_datetime(
            factor["dividOperateDate"], errors="coerce")
        factor["backAdjustFactor"] = pd.to_numeric(
            factor["backAdjustFactor"], errors="coerce")
        factor = (factor[["dividOperateDate", "backAdjustFactor"]]
                  .dropna().sort_values("dividOperateDate")
                  .drop_duplicates("dividOperateDate", keep="last"))
        price = pd.merge_asof(
            price.sort_values("date"), factor,
            left_on="date", right_on="dividOperateDate", direction="backward",
        ).drop(columns="dividOperateDate")
        price["backAdjustFactor"] = price["backAdjustFactor"].fillna(1.0)

    price["date"] = price["date"].dt.strftime("%Y-%m-%d")
    price = price.sort_values("date").reset_index(drop=True)
    price.to_csv(out, index=False, encoding="utf-8-sig")
    return f"{len(price):,} rows"


def _worker_init():
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"BaoStock login failed: {lg.error_msg}")
    atexit.register(bs.logout)


def _worker_task(args):
    code, start, ipo, out = args
    try:
        return code, download_one(code, start, ipo, out), None, False
    except BlacklistedError as e:
        return code, None, str(e), True
    except Exception as e:
        return code, None, str(e), False


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    pause = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    if workers > 2:
        print(f"警告：{workers} 进程有被 Baostock 封禁的风险（建议 ≤2）。")

    uni = existing_universe()
    stocks = get_stock_list()

    # 重要缺失大盘股（历史数据缺口，不是新股），需补全 2015-2026
    IMPORTANT_MISSING = {
        "sh.600036", "sh.600028", "sh.600030", "sh.600031",
        # 如需补更多，按 sh.6xxxxx / sz.xxxxxx 格式追加
    }

    tasks = []
    skipped = 0
    for r in stocks.itertuples(index=False):
        nc = norm_code(r.code)
        ipo = str(r.ipoDate) if r.ipoDate else ""
        out = str(r.outDate) if r.outDate else ""
        # 2015 年前已退市的与回测无关，跳过
        if out and out < "2015-01-01":
            continue
        if nc in uni:
            start = NEW_START          # 已有股票只补 2026 增量
        elif r.code in IMPORTANT_MISSING:
            start = HIST_START         # 重要缺失股补全历史
        else:
            skipped += 1               # 其他缺失股（冷门/退市/新股）暂不处理
            continue
        tasks.append((r.code, start, ipo, out))

    n_incr = sum(1 for t in tasks if t[1] == NEW_START)
    n_full = len(tasks) - n_incr
    print(f"待处理 {len(tasks)} 只（增量补 2026：{n_incr}，补全历史：{n_full}），"
          f"跳过 {skipped} 只非重要缺失，目标终点 {NEW_END}")

    t0 = time.time()
    done = 0
    failed = []
    blacklisted = False
    pool = mp.Pool(workers, initializer=_worker_init)
    try:
        for code, status, err, is_black in pool.imap_unordered(_worker_task, tasks):
            if is_black:
                blacklisted = True
                print(f"\n{'='*60}\n[熔断] {code} 返回黑名单：{err}")
                print("立即停止，避免延长封禁。已下载文件不重复，解除后续跑即可。\n"
                      + "="*60)
                break
            done += 1
            el = time.time() - t0
            eta = el / done * (len(tasks) - done)
            if err:
                failed.append((code, err))
                print(f"[{done:>5}/{len(tasks)}] {code}: FAILED - {err}")
            else:
                print(f"[{done:>5}/{len(tasks)}] {code}: {status}"
                      f"  ({el/done:.1f}s/只, 剩余约 {eta/60:.0f}min)")
            if pause:
                time.sleep(pause)
    finally:
        pool.terminate()
        pool.join()

    if failed:
        print(f"\n失败 {len(failed)} 只（重跑同一命令会自动续传）：")
        for c, m in failed[:40]:
            print(f"  {c}: {m}")
    print(f"\n本轮完成 {done} 只，用时 {time.time()-t0:.0f}s，输出 {RAW}")
    if blacklisted:
        print("状态：触发熔断。等待封禁解除（通常 1 小时内）后重跑本脚本续传。")


if __name__ == "__main__":
    main()
