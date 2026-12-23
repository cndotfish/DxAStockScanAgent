# -*- coding: utf-8 -*-
"""每日收盘前扫描入口（供 Windows 任务计划程序 / 手动命令行调用）。

用法：
    python run_daily_scan.py                          # auto：交易日盘中用实时快照，盘后扫最近收盘日
    python run_daily_scan.py --mode intraday          # 强制盘中实时快照
    python run_daily_scan.py --mode post              # 强制盘后扫描
    python run_daily_scan.py --limit 50               # 小样本冒烟测试
"""
import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import live_scanner
import portfolio_store as store


def main():
    parser = argparse.ArgumentParser(description="策略组合每日扫描：买入信号 + 持仓卖出检查")
    parser.add_argument("--mode", choices=["auto", "intraday", "post"], default="auto",
                        help="auto=自动识别，intraday=强制盘中实时，post=强制盘后，默认 auto")
    parser.add_argument("--limit", type=int, default=None, help="仅扫描前 N 只股票（冒烟测试用）")
    args = parser.parse_args()
    store.ensure_default_strategies()
    res = live_scanner.scan_once(mode=args.mode, limit=args.limit, trigger_type="scheduled")
    print(res.get("message", res))
    if res.get("error"):
        print(res["error"])
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
