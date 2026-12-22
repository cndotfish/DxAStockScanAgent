"""
TP/SL 出场回测 CLI（大盈小亏：止盈 +TP%、止损 -SL%）
====================================================
用法示例：
    python run_backtest_tpsl.py --tp 15 --sl 5 --maxhold 20,30,60
    python run_backtest_tpsl.py --tp 15 --sl 5 --maxhold 20 --random 5000

默认：模型四（仙鹤）、近1年、次日开盘、不计成本。
出场：浮盈触及 +TP% 止盈，浮亏触及 -SL% 止损，否则持有 maxhold 天收盘卖出。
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
    parser = argparse.ArgumentParser(description="A股 TP/SL 出场回测")
    parser.add_argument("--tp", type=float, default=15.0, help="止盈百分比，默认 15")
    parser.add_argument("--sl", type=float, default=5.0, help="止损百分比，默认 5")
    parser.add_argument("--maxhold", default="20,30,60", help="时间止损(交易日)逗号分隔")
    parser.add_argument("--start", default=None, help="回测起始日期 YYYYMMDD")
    parser.add_argument("--end", default=None, help="回测截止日期 YYYYMMDD")
    parser.add_argument("--model", default="仙鹤", help="模型过滤子串")
    parser.add_argument("--limit", type=int, default=None, help="仅扫描前N只（冒烟测试）")
    parser.add_argument("--random", type=int, default=0, help="随机对照样本数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    args = parser.parse_args()

    maxholds = [int(x) for x in args.maxhold.split(",") if x.strip()]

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
    print(f"止盈 +{args.tp}% / 止损 -{args.sl}% / 时间止损 {maxholds} / 模型 {args.model!r}")

    trades = be.run_backtest_tpsl(sds, dates, args.tp, args.sl, maxholds, model_filter=args.model)
    print(f"\n信号命中交易数: {len(trades)}")
    if trades.empty:
        print("无命中信号，退出。")
        return

    stats, by_type = be.summarize_tpsl(trades)
    print_summary("信号组汇总(全部时间止损合并)", stats)
    print("\n--- 按出场类型 ---")
    print(by_type.to_string(index=False))
    print("\n--- 按时间止损 ---")
    by_mh = (
        trades.groupby("时间止损")["收益"]
        .agg(样本数="count", 胜率=lambda s: (s > 0).mean(), 平均收益="mean", 中位数="median")
        .reset_index()
    )
    print(by_mh.to_string(index=False))
    print(f"持有天数: 均值 {trades['持有天数'].mean():.1f}  中位 {trades['持有天数'].median():.0f}")

    be.ensure_backtest_dir()
    tag = f"{dates.min().strftime('%Y%m%d')}_{dates.max().strftime('%Y%m%d')}"
    detail_path = f"{be.BACKTEST_OUT_DIR}/回测明细_TP{int(args.tp)}_SL{int(args.sl)}_{tag}.xlsx"
    trades.to_excel(detail_path, index=False)
    print(f"\n明细已保存: {detail_path}")

    if args.random > 0:
        rnd = be.random_baseline_tpsl(sds, dates, args.tp, args.sl, maxholds, args.random, seed=args.seed)
        rstats, _ = be.summarize_tpsl(rnd)
        print_summary(f"随机对照 (N={len(rnd)})", rstats)
        print("\n--- 信号组 vs 随机组 ---")
        print(be.compare(trades, rnd).to_string())
        rnd.to_excel(f"{be.BACKTEST_OUT_DIR}/随机对照_TP{int(args.tp)}_SL{int(args.sl)}_{tag}.xlsx", index=False)


if __name__ == "__main__":
    main()
