"""
模型二专用回测 CLI（倍量大阳_两日缩量回踩 / 森麒麟型）
====================================================
出场规则（逐日扫描，止损优先）：
- 止盈 +7%（盘中最高触及，跳空高开按开盘价成交）
- 止损 -3%（收盘价浮亏触及，收盘价成交）
- 3天无浮盈（持有3个交易日盘中最高价从未超过买入价）→ 第3日收盘卖
- 最长持有 20 个交易日 → 第20日收盘卖
浮盈口径 = 盘中最高价 > 买入价；一旦浮盈过即进入跟踪模式（不再受3天时间止损约束）。

每命中一笔立即打印：代码/信号日/入场日/买入价/出场日/卖出价/持有天数/最高浮盈/最高浮盈日期/收益/出场类型

用法示例：
    python run_backtest_model2.py                          # 全市场、近1年、默认参数
    python run_backtest_model2.py --start 20250101 --end 20261222
    python run_backtest_model2.py --limit 50               # 仅前50只（冒烟测试）
    python run_backtest_model2.py --sl 5 --tp 15 --obs 3 --maxhold 20 --random 5000
    python run_backtest_model2.py --min-amp 10 --entry next_open
    python run_backtest_model2.py --min-amp 10 --market-filter --mf-ma 60 --mf-breadth 0.5
    python run_backtest_model2.py --min-amp 10 --market-filter --mf-ma 60 --mf-breadth 0.4 --exit-mode dual
"""
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm

import backtest_engine as be


def fmt_pct(x):
    return "—" if pd.isna(x) else f"{x:.2%}"


def print_summary(title, stats):
    print(f"\n===== {title} =====")
    for k, v in stats.items():
        if k in ("胜率", "平均收益", "中位数收益", "最高浮盈均值", "最高浮盈中位数"):
            print(f"  {k}: {fmt_pct(v)}")
        elif isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")


def summarize_model2(trades):
    """模型二出场汇总：返回 (stats_dict, by_type_df)。"""
    if trades is None or trades.empty:
        return {}, pd.DataFrame()
    r = trades["收益"]
    wins = r[r > 0]
    losses = r[r < 0]
    gross_loss = -losses.sum()
    stats = {
        "样本数": len(trades),
        "胜率": (r > 0).mean(),
        "平均收益": r.mean(),
        "中位数收益": r.median(),
        "总收益(累加)": r.sum(),
        "盈亏比": wins.sum() / gross_loss if gross_loss > 0 else float("inf"),
        "最大单笔盈利": r.max(),
        "最大单笔亏损": r.min(),
        "最高浮盈均值": trades["最高浮盈"].mean(),
        "最高浮盈中位数": trades["最高浮盈"].median(),
    }
    by_type = (
        trades.groupby("出场类型")["收益"]
        .agg(样本数="count", 胜率=lambda s: (s > 0).mean(), 平均收益="mean", 中位数="median")
        .reset_index()
    )
    return stats, by_type


def random_baseline_model2(sds, dates, sl_pct, tp_pct, obs_days, max_hold, n_samples, seed=0, entry_mode="close",
                            exit_mode="fixed", trend_close_gain_pct=4.0, trend_max_hold=40):
    """随机对照：随机 (股票, 日期)，套与信号组相同的模型二出场规则。"""
    rng = np.random.default_rng(seed)
    if not sds:
        return pd.DataFrame()
    date_arr = np.array(dates)
    rows = []
    attempts = 0
    while len(rows) < n_samples and attempts < n_samples * 20:
        attempts += 1
        sd = sds[int(rng.integers(0, len(sds)))]
        D = date_arr[int(rng.integers(0, len(date_arr)))]
        cutoff = int(np.searchsorted(sd.dates_arr, D, side="right")) - 1
        if cutoff + 1 < 60:
            continue
        t = be.evaluate_entry_model2(sd, cutoff, sl_pct=sl_pct, tp_pct=tp_pct, obs_days=obs_days, max_hold=max_hold,
                                     entry_mode=entry_mode, exit_mode=exit_mode,
                                     trend_close_gain_pct=trend_close_gain_pct, trend_max_hold=trend_max_hold)
        if t is not None:
            t["模型"] = "随机对照"
            rows.append(t)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="模型二专用三段式出场回测")
    parser.add_argument("--sl", type=float, default=3.0, help="止损百分比（收盘价口径），默认 3")
    parser.add_argument("--tp", type=float, default=7.0, help="止盈百分比（盘中最高口径），默认 7")
    parser.add_argument("--obs", type=int, default=3, help="无浮盈时间止损天数，默认 3")
    parser.add_argument("--maxhold", type=int, default=20, help="最长持有交易日数，默认 20")
    parser.add_argument("--start", default=None, help="回测起始日期 YYYYMMDD")
    parser.add_argument("--end", default=None, help="回测截止日期 YYYYMMDD")
    parser.add_argument("--limit", type=int, default=None, help="仅扫描前N只（冒烟测试）")
    parser.add_argument("--random", type=int, default=0, help="随机对照样本数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--min-amp", type=float, default=10.0, help="近3月收盘振幅下限（%%），默认 10；0 表示不过滤")
    parser.add_argument("--entry", choices=["close", "next_open"], default="close",
                        help="买入时点：close=信号日尾盘收盘价（默认），next_open=信号次日开盘价")
    parser.add_argument("--market-filter", action="store_true",
                        help="启用市场环境过滤（全市场等权指数趋势 + 市场宽度），弱市不开仓")
    parser.add_argument("--mf-ma", type=int, default=60, help="市场趋势均线周期，默认 60")
    parser.add_argument("--mf-breadth", type=float, default=0.5, help="市场宽度阈值，默认 0.5")
    parser.add_argument("--exit-mode", choices=["fixed", "dual"], default="fixed",
                        help="出场模式：fixed=原 TP7/SL3/obs3/maxhold（默认）；dual=强收盘转MA5趋势持有")
    parser.add_argument("--trend-close-gain", type=float, default=4.0,
                        help="dual 模式：首次触及止盈日，收盘浮盈达到该百分比(%%且收盘>=MA5)才转趋势，默认 4")
    parser.add_argument("--trend-hold", type=int, default=40,
                        help="dual 模式：趋势持有最长交易日数，默认 40")
    args = parser.parse_args()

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
    print(f"模型: 模型二(model_double_volume)")
    print(f"出场: 止盈 +{args.tp}%(盘中最高) / 止损 -{args.sl}%(收盘价) / {args.obs}天无浮盈 / 最长持有 {args.maxhold} 交易日")
    print(f"过滤: 近3月振幅>={args.min_amp:g}% / 买入时点={args.entry}")
    if args.exit_mode == "dual":
        print(f"出场模式: dual（触及+{args.tp:g}%当日收盘>={args.trend_close_gain:g}%且>=MA5转趋势，"
              f"收盘跌破MA5卖出，趋势最长{args.trend_hold}天）")
    else:
        print("出场模式: fixed")
    print()

    market_allow = None
    if args.market_filter:
        # 用完整交易日历计算等权指数/MA/宽度，避免回测起点前 MA 预热缺失
        reg_calendar = calendar[calendar <= dates.max()]
        regime = be.build_market_regime(sds, reg_calendar, ma_period=args.mf_ma)
        date_pos = reg_calendar.get_indexer(dates)
        market_allow = (
            (regime["close"][date_pos] > regime["ma"][date_pos])
            & (regime["breadth"][date_pos] > args.mf_breadth)
        )
        print(
            f"市场过滤(等权指数>MA{args.mf_ma} + 宽度>{args.mf_breadth:.0%}): "
            f"允许开仓 {int(market_allow.sum())}/{len(dates)} 个交易日"
        )
        print()

    trades = []
    for di, D in enumerate(tqdm(dates, desc="回测扫描")):
        if market_allow is not None and not market_allow[di]:
            continue
        for sd in sds:
            cutoff = be._cutoff(sd, D)
            if cutoff + 1 < 60:
                continue
            pattern, info = be.signal_as_of_model2(sd, cutoff, min_amp=args.min_amp / 100.0)
            if not pattern:
                continue
            t = be.evaluate_entry_model2(
                sd, cutoff, sl_pct=args.sl, tp_pct=args.tp, obs_days=args.obs, max_hold=args.maxhold,
                entry_mode=args.entry, exit_mode=args.exit_mode,
                trend_close_gain_pct=args.trend_close_gain, trend_max_hold=args.trend_hold,
            )
            if t is None:
                continue
            t["模型"] = pattern
            t["大周期"] = info
            trades.append(t)
            print(
                f"{t['代码']} 信号{t['信号日'].date()} 入{t['入场日'].date()}@{t['入场价']:.2f} "
                f"出{t['出场日'].date()}@{t['出场价']:.2f} 持有{t['持有天数']}天 "
                f"最高浮盈{t['最高浮盈']:.2%}({t['最高浮盈日期'].date()}) "
                f"收益{t['收益']:.2%} {t['出场类型']}",
                flush=True,
            )

    trades = pd.DataFrame(trades)
    print(f"\n信号命中交易数: {len(trades)}")
    if trades.empty:
        print("无命中信号，退出。")
        return

    stats, by_type = summarize_model2(trades)
    print_summary("模型二信号汇总", stats)
    print("\n--- 按出场类型 ---")
    print(by_type.to_string(index=False))
    print(
        f"持有天数: 均值 {trades['持有天数'].mean():.1f}  中位 {trades['持有天数'].median():.0f}"
    )

    be.ensure_backtest_dir()
    tag = f"{dates.min().strftime('%Y%m%d')}_{dates.max().strftime('%Y%m%d')}"
    amp_tag = f"_amp{args.min_amp:g}" if args.min_amp > 0 else ""
    mf_tag = "_MF" if args.market_filter else ""
    entry_tag = "_nextopen" if args.entry == "next_open" else ""
    exit_tag = "_dual" if args.exit_mode == "dual" else ""
    detail_path = (
        f"{be.BACKTEST_OUT_DIR}/回测明细_模型2_SL{int(args.sl)}_TP{int(args.tp)}"
        f"_持有{args.maxhold}{amp_tag}{entry_tag}{exit_tag}{mf_tag}_{tag}.xlsx"
    )
    trades.to_excel(detail_path, index=False)
    print(f"\n明细已保存: {detail_path}")

    if args.random > 0:
        random_dates = dates[market_allow] if market_allow is not None else dates
        rnd = random_baseline_model2(
            sds, random_dates, args.sl, args.tp, args.obs, args.maxhold, args.random, seed=args.seed,
            entry_mode=args.entry, exit_mode=args.exit_mode,
            trend_close_gain_pct=args.trend_close_gain, trend_max_hold=args.trend_hold,
        )
        rstats, _ = summarize_model2(rnd)
        print_summary(f"随机对照 (N={len(rnd)})", rstats)
        rnd.to_excel(
            f"{be.BACKTEST_OUT_DIR}/随机对照_模型2_SL{int(args.sl)}_TP{int(args.tp)}"
            f"_持有{args.maxhold}{amp_tag}{entry_tag}{exit_tag}{mf_tag}_{tag}.xlsx",
            index=False,
        )


if __name__ == "__main__":
    main()
