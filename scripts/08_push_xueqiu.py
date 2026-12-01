# -*- coding: utf-8 -*-
"""把主策略 Top100 月末持仓压缩成雪球组合可接受的 Top-N 整数权重，并支持一键推送。

雪球组合的两个硬约束：
    1. 成分股上限 30 只；
    2. 权重只能填整数百分比（页面滑块最小步长 1%）。

主策略是 100 只、单只 1.2%–2.0%，两者无法直接对应，因此压缩规则为：
    1. 取当期权重最大的 N 只（默认 30）；
    2. 按原始权重等比放大到 100%；
    3. 最大余数法（Hamilton）取整，保证每只 ≥1%、合计正好 100%。

该组合是主策略的「代表组合（proxy）」，不是 100 只的精确复刻；被剔除股票的
权重占比、以及取整前后的权重偏离都会打印出来，供报告披露跟踪误差。

用法：
    python 08_push_xueqiu.py                        # 只生成目标权重，不联网
    python 08_push_xueqiu.py --top 25               # 改成分股数量
    python 08_push_xueqiu.py --date 2026-11-30      # 指定调仓日
    python 08_push_xueqiu.py --cube ZH123456 --push # 真正调仓（需先配置 Cookie）

Cookie 读取顺序：环境变量 XUEQIU_COOKIE > 仓库根目录 .xueqiu_cookie 文件。
两者都不要提交到 git（.gitignore 已忽略 .xueqiu_cookie）。

输出：
    results/xueqiu/xueqiu_target_YYYY-MM-DD.yaml   目标权重清单（可直接人工录入）
"""
import argparse
import concurrent.futures
import json
import math
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_HOLDINGS = REPO / "results" / "main_strategy" / "holdings_2026.xlsx"
OUT_DIR = REPO / "results" / "xueqiu"
MAX_NAMES = 30          # 雪球组合成分股上限
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")


# ---------------------------------------------------------------- 目标权重

def load_latest(path, date):
    """读取某个月末的持仓，按权重降序返回。"""
    df = pd.read_excel(path)
    if date is None:
        date = str(df["日期"].max())[:10]
    sub = df[df["日期"].astype(str).str[:10] == date].copy()
    if sub.empty:
        raise SystemExit(f"{path} 中没有 {date} 的持仓记录")
    return date, sub.sort_values("权重", ascending=False).reset_index(drop=True)


def hamilton(weights, total=100):
    """最大余数法取整：先向下取整，剩下的名额按小数部分从大到小分配。"""
    raw = weights / weights.sum() * total
    base = [int(math.floor(x)) for x in raw]
    rest = total - sum(base)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - base[i], reverse=True)
    for i in order[:rest]:
        base[i] += 1
    # 兜底：权重极小时可能取到 0，从最大的一只挪过来，保证每只至少 1%
    while min(base) < 1:
        j = base.index(min(base))
        k = base.index(max(base))
        if base[k] <= 1:
            raise SystemExit("目标数量过多，无法保证每只权重 ≥1%")
        base[j] += 1
        base[k] -= 1
    return base


def to_targets(sub, top):
    """Top-N 等比放大 + 整数取整。"""
    use = sub.head(top).copy()
    use["权重_整数"] = hamilton(use["权重"].values)
    return use


def xq_symbol(code):
    """600161.SH -> SH600161（雪球行情与组合接口的写法）。"""
    c, m = str(code).split(".")
    return f"{m.upper()}{c}"


# ---------------------------------------------------------------- 输出

def report(date, sub, use, top):
    dropped = 1 - use["权重"].sum()
    print(f"\n调仓日 {date}  原始持仓 {len(sub)} 只  →  雪球组合 {len(use)} 只")
    print(f"未纳入的 {len(sub) - len(use)} 只合计权重 {dropped:.2%}（组合内权重已等比放大）")
    print("-" * 56)
    print(f"{'代码':<10}{'名称':<10}{'原权重':>8}{'雪球权重':>10}")
    for _, r in use.iterrows():
        print(f"{r['股票代码']:<10}{r['股票名称']:<10}"
              f"{r['权重(%)']:>7.2f}%{r['权重_整数']:>9}%")
    print("-" * 56)
    print(f"合计 {int(use['权重_整数'].sum())}%   单只区间 "
          f"{int(use['权重_整数'].min())}%–{int(use['权重_整数'].max())}%")
    # 取整前后在同一组股票上的相对偏离
    scaled = use["权重"] / use["权重"].sum() * 100
    l1 = (scaled - use["权重_整数"]).abs().sum()
    print(f"取整造成的权重绝对偏离（L1）{l1:.2f} 个百分点，"
          f"平均每只 {l1 / len(use):.2f}pp")
    if len(use) > MAX_NAMES:
        raise SystemExit(f"雪球组合最多 {MAX_NAMES} 只，请把 --top 调到 {MAX_NAMES} 以内")


def write_yaml(date, use, cube):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"xueqiu_target_{date}.yaml"
    lines = [
        f"# 由 scripts/08_push_xueqiu.py 生成，日期 {date}",
        "# 雪球组合权重为整数百分比，合计 100%，不含现金",
        f"cube_symbol: {cube or 'ZH000000'}",
        "mode: replace",
        f'comment: "{date} 月末调仓"',
        "targets:",
    ]
    for _, r in use.iterrows():
        lines.append(f"  - {{ symbol: {xq_symbol(r['股票代码'])}, "
                     f"weight: {int(r['权重_整数'])} }}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n目标权重已写入 {out.relative_to(REPO)}")
    return out


# ---------------------------------------------------------------- 雪球接口

def read_cookie():
    cookie = os.environ.get("XUEQIU_COOKIE", "").strip()
    if cookie:
        return cookie
    p = REPO / ".xueqiu_cookie"
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    raise SystemExit("未找到 Cookie：请设置环境变量 XUEQIU_COOKIE，"
                     "或把整行 Cookie 写入仓库根目录 .xueqiu_cookie")


def _request(url, cookie, data=None, referer="https://xueqiu.com/"):
    headers = {
        "User-Agent": UA,
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Accept-Encoding": "identity",     # 避免 gzip，urllib 不解压
        "Cookie": cookie,
        "Referer": referer,
        "Origin": "https://xueqiu.com",
        "X-Requested-With": "XMLHttpRequest",
    }
    body = None
    if data is not None:
        body = urllib.parse.urlencode(data).encode("utf-8")
        headers["Content-Type"] = "application/x-www-form-urlencoded; charset=UTF-8"
    req = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:300]
        raise SystemExit(f"HTTP {e.code} {url}\n{detail}")


def fetch_prev(cube, cookie):
    """读取组合当前持仓，用于判断哪些股票是已持仓、哪些是新加。"""
    url = ("https://xueqiu.com/cubes/rebalancing/current.json?"
           + urllib.parse.urlencode({"cube_symbol": cube}))
    try:
        data = _request(url, cookie, referer=f"https://xueqiu.com/P/{cube}")
    except SystemExit:
        return {}
    rb = data.get("last_rb") or data.get("last_success_rb") or data
    out = {}
    for h in rb.get("holdings") or []:
        sym = h.get("stock_symbol")
        if sym:
            out[sym] = h
    return out


def fetch_quotes(symbols, cookie):
    url = ("https://stock.xueqiu.com/v5/stock/batch/quote.json?"
           + urllib.parse.urlencode({"symbol": ",".join(symbols)}))
    data = _request(url, cookie)
    quotes = {}
    for item in data.get("data", {}).get("items", []):
        q = item.get("quote") or item
        if q.get("symbol"):
            quotes[q["symbol"]] = q
    return quotes


def search_stock(symbol, cookie):
    url = ("https://xueqiu.com/stock/search.json?"
           + urllib.parse.urlencode({"code": symbol, "size": 5}))
    data = _request(url, cookie)
    for s in data.get("stocks", []):
        if str(s.get("code")) == symbol:
            return s
    stocks = data.get("stocks") or []
    if not stocks:
        raise SystemExit(f"雪球搜不到 {symbol}")
    return stocks[0]


def build_holdings(use, cube, cookie):
    """构造调仓接口要求的完整目标持仓（雪球要求提交全量，未变动的也算）。"""
    syms = [xq_symbol(c) for c in use["股票代码"]]
    prev = fetch_prev(cube, cookie)
    quotes = fetch_quotes(syms, cookie)
    # 新加的股票要用检索接口补 stock_id / 行业字段，该接口单次约 20 秒，并发拉取
    new_syms = [s for s in syms if s not in prev]
    searched = {}
    if new_syms:
        print(f"查询 {len(new_syms)} 只新股票的雪球基础信息（并发，约 1 分钟）...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for sym, info in zip(new_syms, pool.map(lambda s: search_stock(s, cookie), new_syms)):
                searched[sym] = info
    holdings = []
    for sym, (_, row) in zip(syms, use.iterrows()):
        w = int(row["权重_整数"])
        q = quotes.get(sym, {})
        price = q.get("current") or q.get("last_close")
        if price is None:
            raise SystemExit(f"取不到 {sym} 的价格，暂不能调仓")
        if price < 1:
            print(f"警告：{row['股票名称']}({sym}) 价格 {price} 元低于 1 元，雪球可能拒收")
        pct = q.get("percent") or 0
        chg = q.get("chg") or 0
        old = prev.get(sym)
        if old:                                   # 已持仓：14 字段标准格式
            holdings.append({
                "stock_id": old.get("stock_id"),
                "weight": w,
                "segment_name": old.get("segment_name", ""),
                "segment_id": old.get("segment_id", 0),
                "stock_name": q.get("name") or old.get("stock_name"),
                "stock_symbol": sym,
                "segment_color": old.get("segment_color") or "#cccccc",
                "proactive": w != old.get("weight"),
                "volume": old.get("volume", 0),
                "textname": f"{q.get('name') or old.get('stock_name')}({sym})",
                "url": f"/S/{sym}",
                "price": price,
                "percent": pct,
                "flag": 1,
            })
        else:                                     # 首次添加：检索接口补齐行业字段
            s = searched[sym]
            name = q.get("name") or s.get("name")
            holdings.append({
                "chg": chg,
                "code": sym,
                "current": price,
                "flag": s.get("flag") or 1,
                "ind_color": s.get("ind_color") or "#cccccc",
                "ind_id": s.get("indId") or s.get("ind_id") or 0,
                "ind_name": s.get("ind_name") or "",
                "name": name,
                "percent": pct,
                "stock_id": s.get("stock_id"),
                "textname": f"{name}({sym})",
                "segment_name": s.get("ind_name") or "",
                "weight": w,
                "url": f"/S/{sym}",
                "proactive": True,
                "price": price,
            })
    # 上一期有、这一期没有的股票：提交 weight=0 让服务端卖出
    now = set(syms)
    for sym, h in prev.items():
        if sym not in now and (h.get("weight") or 0) > 0:
            holdings.append({
                "stock_id": h.get("stock_id"),
                "weight": 0,
                "segment_name": h.get("segment_name", ""),
                "segment_id": h.get("segment_id", 0),
                "stock_name": h.get("stock_name"),
                "stock_symbol": sym,
                "segment_color": h.get("segment_color") or "#cccccc",
                "proactive": True,
                "volume": h.get("volume", 0),
                "textname": f"{h.get('stock_name')}({sym})",
                "url": f"/S/{sym}",
                "price": h.get("price") or 0,
                "percent": h.get("percent") or 0,
                "flag": 1,
            })
    return holdings


def push(cube, holdings, date, cookie):
    total = sum(h["weight"] for h in holdings)
    if total > 100:
        raise SystemExit(f"目标总权重 {total}% 超过 100%")
    data = {
        "cube_symbol": cube,
        "cash": 100 - total,
        "segment": "true",
        "holdings": json.dumps(holdings, ensure_ascii=False),
        "comment": f"{date} 月末调仓",
    }
    url = "https://xueqiu.com/cubes/rebalancing/create.json"
    res = _request(url, cookie, data=data,
                   referer=f"https://xueqiu.com/p/update?action=holdings&symbol={cube}")
    # 雪球调仓成功也可能返回非零 error_code，不能只看它
    print("\n接口返回：", json.dumps(res, ensure_ascii=False)[:400])
    if res.get("error_code") not in (None, 0, "0"):
        print("提示：返回了 error_code，请到组合页面核对最新调仓是否已生效")


# ---------------------------------------------------------------- 入口

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(DEFAULT_HOLDINGS))
    ap.add_argument("--date", default=None, help="调仓日，默认取最新一期")
    ap.add_argument("--top", type=int, default=MAX_NAMES)
    ap.add_argument("--cube", default=None, help="组合代码，如 ZH123456")
    ap.add_argument("--push", action="store_true", help="真正提交调仓，不加则只预览")
    args = ap.parse_args()

    date, sub = load_latest(Path(args.file), args.date)
    use = to_targets(sub, args.top)
    report(date, sub, use, args.top)
    write_yaml(date, use, args.cube)

    if not args.push:
        print("\n当前为预览模式，未提交。确认无误后加 --cube ZHxxxxxx --push 执行。")
        return
    if not args.cube:
        raise SystemExit("提交调仓需要 --cube 组合代码")
    cookie = read_cookie()
    holdings = build_holdings(use, args.cube, cookie)
    push(args.cube, holdings, date, cookie)


if __name__ == "__main__":
    main()
