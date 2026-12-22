"""
历史回测 CLI
============
用法示例：
    python run_backtest.py --limit 200                     # 冒烟测试：前200只
    python run_backtest.py --start 20250101 --end 20251222 # 全市场、指定区间
    python run_backtest.py --hold 15,30,60 --random 5000   # 叠加5000个随机对照样本

默认：仅模型四（filter="仙鹤"）、近1年、不计成本、次日开盘入场。
"""
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import argparse

import pandas as pd

import backtest_engine as be


def fmt_pct(x):
    return "—" if pd.isna(x) else f"{x:.2%}"


def print_summary(title, stats):
    print(f"\n===== {title} =====")
    for k, v in stats.items():
        if k in ("胜率", "平均收益", "中位数收益"):
            print(f"  {k}: {fmt_pct(v)}")
        elif isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")


def main():
    parser = argparse.ArgumentParser(description="A股历史回测（固定持有期基准）")
    parser.add_argument("--start", default=None, help="回测起始日期 YYYYMMDD，默认=结束日往前365天")
    parser.add_argument("--end", default=None, help="回测截止日期 YYYYMMDD，默认=缓存最新交易日")
    parser.add_argument("--hold", default="15,30,60", help="持有期(交易日)逗号分隔，默认 15,30,60")
    parser.add_argument("--model", default="仙鹤", help="模型过滤子串，默认 仙鹤(模型四)")
    parser.add_argument("--limit", type=int, default=None, help="仅扫描前N只股票（冒烟测试用）")
    parser.add_argument("--random", type=int, default=0, help="随机对照样本数，0=不跑")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    args = parser.parse_args()

    hold_days = [int(x) for x in args.hold.split(",") if x.strip()]

    symbols = be.list_cached_symbols()
    if args.limit:
        symbols = symbols[: args.limit]
    print(f"缓存股票数: {len(symbols)}")

    sds = []
    for sym in symbols:
        df = be.load_history(sym)
        if df is not None:
            sds.append(be.StockData(sym, df))
    print(f"加载成功: {len(sds)} 只")

    if not sds:
        print("无可用历史数据，退出。")
        return

    calendar = be.build_calendar(sds)
    end = pd.Timestamp(args.end) if args.end else calendar.max()
    start = pd.Timestamp(args.start) if args.start else (end - pd.Timedelta(days=365))
    dates = calendar[(calendar >= start) & (calendar <= end)]
    print(f"回测区间: {dates.min().date()} ~ {dates.max().date()}，交易日 {len(dates)} 天")
    print(f"持有期: {hold_days}，模型过滤: {args.model!r}")

    trades = be.run_backtest(sds, dates, hold_days, model_filter=args.model)
    print(f"\n信号命中交易数: {len(trades)}")

    if trades.empty:
        print("无命中信号，退出。")
        return

    stats, by_hold, by_model = be.summarize(trades)
    print_summary("信号组汇总", stats)
    print("\n--- 按持有期 ---")
    print(by_hold.to_string(index=False))
    print("\n--- 按模型 ---")
    print(by_model.to_string(index=False))

    be.ensure_backtest_dir()
    tag = f"{dates.min().strftime('%Y%m%d')}_{dates.max().strftime('%Y%m%d')}"
    detail_path = f"{be.BACKTEST_OUT_DIR}/回测明细_{tag}.xlsx"
    trades.to_excel(detail_path, index=False)
    print(f"\n明细已保存: {detail_path}")

    if args.random > 0:
        rnd = be.random_baseline(sds, dates, hold_days, args.random, seed=args.seed)
        rstats, _, _ = be.summarize(rnd)
        print_summary(f"随机对照 (N={len(rnd)})", rstats)
        print("\n--- 信号组 vs 随机组 ---")
        print(be.compare(trades, rnd).to_string())
        rnd.to_excel(f"{be.BACKTEST_OUT_DIR}/随机对照_{tag}.xlsx", index=False)


if __name__ == "__main__":
    main()
