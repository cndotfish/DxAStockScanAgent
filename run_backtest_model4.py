"""
模型四专用回测 CLI（止盈 +20% / 止损 -11% / 最长持有 20 个交易日）
================================================================
规则：
- 仅回测模型四（仙鹤型，model_uptrend_pullback）
- 大周期：月线多头结构/动能 + 周线中长期趋势/回调确认
- 触发信号后次日开盘买入
- 浮盈超过 +20% 卖出；浮亏超过 -11% 卖出
- 未触发止盈/止损时，持有满 20 个交易日按收盘价卖出
用法示例：
    python run_backtest_model4.py                          # 全市场、近1年、默认参数
    python run_backtest_model4.py --start 20250101 --end 20261222
    python run_backtest_model4.py --tp 20 --sl 11 --maxhold 20 --random 5000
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
from stock_patterns import model_uptrend_pullback

MODEL_FILTER = "仙鹤"  # 模型四 pattern 名包含“仙鹤股份型”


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
    parser = argparse.ArgumentParser(description="模型四专用 TP/SL 回测")
    parser.add_argument("--tp", type=float, default=20.0, help="止盈百分比，默认 20")
    parser.add_argument("--sl", type=float, default=11.0, help="止损百分比，默认 11")
    parser.add_argument("--maxhold", type=int, default=20, help="最长持有交易日数，默认 20")
    parser.add_argument("--start", default=None, help="回测起始日期 YYYYMMDD")
    parser.add_argument("--end", default=None, help="回测截止日期 YYYYMMDD")
    parser.add_argument("--limit", type=int, default=None, help="仅扫描前N只（冒烟测试）")
    parser.add_argument("--random", type=int, default=0, help="随机对照样本数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--market-filter", action="store_true", help="启用市场环境过滤（等权指数趋势 + 市场宽度）")
    parser.add_argument("--mf-ma", type=int, default=60, help="市场趋势 MA 周期，默认 60")
    parser.add_argument("--mf-breadth", type=float, default=0.5, help="市场宽度阈值，默认 0.5")
    args = parser.parse_args()

    maxholds = [args.maxhold]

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
    print(f"模型: 模型四({model_uptrend_pullback.__name__})")
    print(f"止盈 +{args.tp}% / 止损 -{args.sl}% / 最长持有 {args.maxhold} 交易日")

    market_allow = None
    if args.market_filter:
        regime = be.build_market_regime(sds, dates, ma_period=args.mf_ma)
        market_allow = (regime["close"] > regime["ma"]) & (regime["breadth"] > args.mf_breadth)
        print(
            f"市场过滤(趋势MA{args.mf_ma} + 宽度>{args.mf_breadth:.0%}): "
            f"允许开仓 {int(market_allow.sum())}/{len(dates)} 个交易日"
        )

    trades = be.run_backtest_tpsl(
        sds, dates, args.tp, args.sl, maxholds, model_filter=MODEL_FILTER, market_allow=market_allow
    )
    print(f"\n信号命中交易数: {len(trades)}")
    if trades.empty:
        print("无命中信号，退出。")
        return

    stats, by_type = be.summarize_tpsl(trades)
    print_summary("模型四信号汇总", stats)
    print("\n--- 按出场类型 ---")
    print(by_type.to_string(index=False))
    print(
        f"持有天数: 均值 {trades['持有天数'].mean():.1f}  "
        f"中位 {trades['持有天数'].median():.0f}"
    )

    be.ensure_backtest_dir()
    tag = f"{dates.min().strftime('%Y%m%d')}_{dates.max().strftime('%Y%m%d')}"
    mf_tag = "_MF" if args.market_filter else ""
    detail_path = (
        f"{be.BACKTEST_OUT_DIR}/回测明细_模型4_TP{int(args.tp)}_SL{int(args.sl)}"
        f"_持有{args.maxhold}{mf_tag}_{tag}.xlsx"
    )
    trades.to_excel(detail_path, index=False)
    print(f"\n明细已保存: {detail_path}")

    if args.random > 0:
        rnd = be.random_baseline_tpsl(
            sds, dates, args.tp, args.sl, maxholds, args.random, seed=args.seed
        )
        rstats, _ = be.summarize_tpsl(rnd)
        print_summary(f"随机对照 (N={len(rnd)})", rstats)
        print("\n--- 信号组 vs 随机组 ---")
        print(be.compare(trades, rnd).to_string())
        rnd.to_excel(
            f"{be.BACKTEST_OUT_DIR}/随机对照_模型4_TP{int(args.tp)}_SL{int(args.sl)}"
            f"_持有{args.maxhold}{mf_tag}_{tag}.xlsx",
            index=False,
        )


if __name__ == "__main__":
    main()
