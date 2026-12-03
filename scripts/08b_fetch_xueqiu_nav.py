# -*- coding: utf-8 -*-
"""抓取雪球组合的每日净值、当前持仓与调仓记录，落盘到 results/xueqiu/。

雪球模拟盘的数据在雪球服务器上，本脚本只负责把它同步成仓库里可提交的 CSV，
方便「回测 + 模拟盘跟踪」形成完整证据链。支持增量更新：已有日期不会重复写入。

抓取内容：
    1. nav_{cube}.csv          每日净值 + 沪深300 基准净值
    2. holdings_{cube}.csv     月末持仓快照（长表，按日期累加）
    3. rebalance_{cube}.csv    调仓记录（提交时间、状态、成分数、现金）

用法：
    python 08b_fetch_xueqiu_nav.py                  # 组合代码自动从目标权重 YAML 读取
    python 08b_fetch_xueqiu_nav.py --cube ZH3692708

Cookie 读取顺序：环境变量 XUEQIU_COOKIE > 仓库根目录 .xueqiu_cookie。
"""
import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT_DIR = REPO / "results" / "xueqiu"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
BENCH = "SH000300"


def read_cookie():
    import os
    cookie = os.environ.get("XUEQIU_COOKIE", "").strip()
    if cookie:
        return cookie
    p = REPO / ".xueqiu_cookie"
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    raise SystemExit("未找到 Cookie：请设置环境变量 XUEQIU_COOKIE，"
                     "或把整行 Cookie 写入仓库根目录 .xueqiu_cookie")


def get_json(url, cookie, referer):
    headers = {
        "User-Agent": UA,
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Accept-Encoding": "identity",
        "Cookie": cookie,
        "Referer": referer,
        "Origin": "https://xueqiu.com",
        "X-Requested-With": "XMLHttpRequest",
    }
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code} {url}\n{e.read().decode('utf-8', 'ignore')[:300]}")


def default_cube():
    """没传 --cube 时，从最近一次生成的目标权重文件里读组合代码。"""
    files = sorted(OUT_DIR.glob("xueqiu_target_*.yaml"))
    for f in reversed(files):
        m = re.search(r"cube_symbol:\s*(ZH\d+)", f.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    raise SystemExit("没有找到组合代码，请用 --cube 指定")


def merge_csv(path, new, keys, sort_by, freeze_success=False):
    """按主键与旧文件合并，新数据覆盖同名行，避免重复追加。

    freeze_success=True 时，已成功成交的持仓快照视为终态不再改写：
    雪球对最近一次调仓返回的是实时权重，重复抓取会把历史快照改成当天的
    漂移权重，导致历史被悄悄重写。pending 行仍可被 success 行覆盖，
    以便记录成交后的真实权重。
    """
    if path.exists() and not new.empty:
        old = pd.read_csv(path, dtype={"股票代码": str})
        if freeze_success and "状态" in old.columns:
            done = set(map(tuple, old.loc[old["状态"] == "success", keys]
                           .astype(str).values))
            fresh = [tuple(map(str, r)) not in done for r in new[keys].values]
            new = pd.concat([old, new[fresh]], ignore_index=True)
        else:
            new = pd.concat([old, new], ignore_index=True)
    if new.empty:
        return new
    return (new.drop_duplicates(subset=keys, keep="last")
            .sort_values(sort_by).reset_index(drop=True))


def fetch_nav(cube, cookie):
    url = ("https://xueqiu.com/cubes/nav_daily/all.json?"
           + urllib.parse.urlencode({"cube_symbol": cube, "page": 1, "size": 2000}))
    data = get_json(url, cookie, f"https://xueqiu.com/P/{cube}")
    series = data if isinstance(data, list) else [data]

    def rows(symbol):
        for s in series:
            if s.get("symbol") != symbol:
                continue
            out = []
            for it in s.get("list") or []:
                date = it.get("date") or it.get("day")
                nav = it.get("nav", it.get("value"))
                if date and nav is not None:
                    out.append({"日期": str(date)[:10], "净值": float(nav)})
            return out
        return []

    df = pd.DataFrame(rows(cube))
    bench = pd.DataFrame(rows(BENCH))
    if df.empty:
        return df, bench
    if not bench.empty:
        df = df.merge(bench.rename(columns={"净值": "基准净值"}), on="日期", how="left")
    return df, bench


def fetch_holdings(cube, cookie):
    url = ("https://xueqiu.com/cubes/rebalancing/current.json?"
           + urllib.parse.urlencode({"cube_symbol": cube}))
    data = get_json(url, cookie, f"https://xueqiu.com/P/{cube}")
    rb = data.get("last_rb") or data.get("last_success_rb") or {}
    if not rb:
        return pd.DataFrame(), rb
    day = pd.to_datetime(rb.get("updated_at"), unit="ms", utc=True)
    day = day.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d")
    rows = [{"日期": day, "股票代码": h.get("stock_symbol"), "股票名称": h.get("stock_name"),
             "权重(%)": h.get("weight"), "状态": rb.get("status")}
            for h in rb.get("holdings") or []]
    return pd.DataFrame(rows), rb


def fetch_rebalances(cube, cookie):
    out = []
    page = 1
    while True:
        url = ("https://xueqiu.com/cubes/rebalancing/history.json?"
               + urllib.parse.urlencode({"cube_symbol": cube, "count": 20, "page": page}))
        data = get_json(url, cookie, f"https://xueqiu.com/P/{cube}")
        for rb in data.get("list") or []:
            ts = pd.to_datetime(rb.get("created_at"), unit="ms", utc=True)
            holdings = rb.get("rebalancing_histories") or []
            out.append({
                "调仓ID": rb.get("id"),
                "提交时间": ts.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M"),
                "状态": rb.get("status"),
                "变动股票数": sum(1 for h in holdings
                                  if (h.get("target_weight") or 0) != (h.get("prev_weight") or 0)),
                "备注": rb.get("comment") or "",
            })
        if page >= (data.get("maxPage") or 1):
            break
        page += 1
    return pd.DataFrame(out)


def summarize(cube, nav):
    print(f"\n组合 {cube}")
    if nav.empty:
        print("  暂无净值数据：组合刚建仓或仍在待成交，等成交后重新运行即可")
        return
    first, last = nav.iloc[0], nav.iloc[-1]
    # 雪球净值从 1.0 起算，累计收益直接与 1.0 比较
    cum = last["净值"] - 1.0
    print(f"  净值区间 {first['日期']} → {last['日期']}，共 {len(nav)} 个交易日")
    print(f"  最新净值 {last['净值']:.4f}，建仓以来累计 {cum:+.2%}")
    if len(nav) >= 2 and "基准净值" in nav and nav["基准净值"].notna().sum() >= 2:
        b = nav.dropna(subset=["基准净值"])
        bret = b.iloc[-1]["基准净值"] / b.iloc[0]["基准净值"] - 1
        print(f"  沪深300 同期 {bret:+.2%}，超额 {cum - bret:+.2%}")
    else:
        print("  沪深300 同期与超额需要至少 2 个交易日，下一交易日起可算")
    peak = nav["净值"].cummax()
    print(f"  最大回撤 {(nav['净值'] / peak - 1).min():.2%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", default=None)
    args = ap.parse_args()
    cube = args.cube or default_cube()
    cookie = read_cookie()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    nav, _ = fetch_nav(cube, cookie)
    nav_path = OUT_DIR / f"nav_{cube}.csv"
    nav = merge_csv(nav_path, nav, ["日期"], ["日期"])
    if not nav.empty:
        nav.to_csv(nav_path, index=False, encoding="utf-8-sig")
        print(f"净值已写入 {nav_path.relative_to(REPO)}（{len(nav)} 行）")

    holdings, rb = fetch_holdings(cube, cookie)
    hold_path = OUT_DIR / f"holdings_{cube}.csv"
    holdings = merge_csv(hold_path, holdings, ["日期", "股票代码"], ["日期", "权重(%)"],
                         freeze_success=True)
    if not holdings.empty:
        holdings.to_csv(hold_path, index=False, encoding="utf-8-sig")
        day = holdings["日期"].max()
        snap = holdings[holdings["日期"] == day]
        print(f"持仓已写入 {hold_path.relative_to(REPO)}"
              f"（提交日 {day}，共 {len(snap)} 只，权重合计 {snap['权重(%)'].sum():.0f}%，"
              f"状态 {snap['状态'].iloc[0]}）")

    reb = fetch_rebalances(cube, cookie)
    reb_path = OUT_DIR / f"rebalance_{cube}.csv"
    reb = merge_csv(reb_path, reb, ["调仓ID"], ["提交时间"])
    if not reb.empty:
        reb.to_csv(reb_path, index=False, encoding="utf-8-sig")
        print(f"调仓记录已写入 {reb_path.relative_to(REPO)}（{len(reb)} 次）")

    summarize(cube, nav)


if __name__ == "__main__":
    main()
