# -*- coding: utf-8 -*-
"""重算四大量价因子库面板，把 npz 从 2025-12-31 延伸到 NEW_END。

注意：force=True 会按当前宽表重算全历史；若增量合并修正了历史数据，
已有月份的因子值也会随之变化，并非仅向 npz 末尾追加新行。

不重新做因子初筛（screen_pass.csv 保持不变，与文档一致）。

用法：python 06_regen_factor_pool.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "baseline"))

import price_volume_baseline as pv   # noqa: E402
import factor_lib.matrices as flm    # noqa: E402
from factor_lib import runner        # noqa: E402

NEW_END = "2026-11-30"
pv.END = NEW_END
print(f"pv.END 已设为 {NEW_END}，开始重算因子面板（force=True）...")

matrices, month_dates = flm.build_matrices(pv.START, pv.END)
print(f"  月份数 {len(month_dates)}，末月 {month_dates[-1].date()}，"
      f"股票数 {matrices['close'].shape[1]}")
benchmark = flm.build_benchmark(pv.START, pv.END)

for family in runner.FAMILIES:
    print(f"\n=== 家族 {family} ===")
    runner.compute_family(family, matrices, month_dates, benchmark, force=True)

print("\n因子面板重算完成。")
