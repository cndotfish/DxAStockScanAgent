import argparse
import os
import sys
import numpy as np
import pandas as pd

# 确保能导入同目录下的 a_stock_scanner.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import a_stock_scanner as scanner


def get_stock_name(symbol: str) -> str:
    """从基础股票池获取名称，失败时返回空字符串"""
    try:
        pool = scanner.get_base_stock_pool()
        matched = pool[pool["代码"] == symbol]
        if not matched.empty:
            return str(matched.iloc[0]["名称"])
    except Exception:
        pass
    return ""


def diagnose_one(symbol: str, as_of_yyyymmdd: str, name: str = ""):
    """独立诊断单只股票在指定收盘日的大周期与模型三逐项条件"""
    as_of_dt = pd.to_datetime(as_of_yyyymmdd, format="%Y%m%d")
    date_str = as_of_dt.strftime("%Y%m%d")

    df_d, df_w, df_m, _ = scanner.fetch_qfq_daily_with_cache(
        symbol=symbol,
        closed_end_date_str=date_str,
        target_date_str=date_str,
        is_intraday=False,
        spot_data=None,
        is_backtest=True,
    )

    if df_d is None or df_d.empty:
        print(f"\n[{symbol} {name}] 诊断终止：未获取到截至 {date_str} 的日线数据。")
        return

    df_d = df_d.copy()
    df_d["date"] = pd.to_datetime(df_d["date"])
    df_d = df_d[df_d["date"] <= as_of_dt].sort_values("date").reset_index(drop=True)

    if len(df_d) < 60:
        print(f"\n[{symbol} {name}] 诊断终止：截至 {date_str} 仅有 {len(df_d)} 根日线（主流程要求 >= 60）。")
        return

    df_d = scanner.calc_indicators(df_d)
    df_idx = df_d.set_index("date")
    df_w = (
        df_idx.resample("W-FRI")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "amount": "sum"})
        .dropna()
        .reset_index()
    )
    df_m = (
        df_idx.resample("ME")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "amount": "sum"})
        .dropna()
        .reset_index()
    )

    last_bar = df_d.iloc[-1]
    actual_date = last_bar["date"].strftime("%Y-%m-%d")
    print(f"\n==================== 独立诊断：{symbol} {name} ====================")
    print(f"设定截止日: {as_of_dt.strftime('%Y-%m-%d')} | 实际最后一根日线: {actual_date} | 日线总数: {len(df_d)}")

    # 1. 大周期共振检查
    mw_ok, mw_info = scanner.check_monthly_and_weekly(df_w, df_m)
    print(f"--- 1. 大周期共振结果: {'通过' if mw_ok else '未通过'} ({mw_info}) ---")
    if len(df_m) < 6 or len(df_w) < 8:
        print(f"  [未过] 周期K线不足 | 月线={len(df_m)}(需>=6), 周线={len(df_w)}(需>=8)")
    else:
        lookback_m = df_m.iloc[-12:] if len(df_m) >= 12 else df_m
        m_high, m_low = lookback_m["high"].max(), lookback_m["low"].min()
        m_close = df_m.iloc[-1]["close"]
        pos_ratio = (m_close - m_low) / (m_high - m_low) if m_high != m_low else np.nan
        cond_pos = (m_high != m_low) and (pos_ratio <= 0.40)

        m_t0, m_t1, m_t2 = df_m.iloc[-1], df_m.iloc[-2], df_m.iloc[-3]
        recent_3m_closes = df_m.iloc[-3:]["close"]
        m_amp = (recent_3m_closes.max() - recent_3m_closes.min()) / recent_3m_closes.min()
        cond_m_amp = m_amp <= 0.30
        min_2m_low = min(m_t0["low"], m_t1["low"])
        cond_m_low = min_2m_low >= m_t2["low"]

        min_2w_low = df_w.iloc[-2:]["low"].min()
        prev_4w_low = df_w.iloc[-6:-2]["low"].min()
        cond_w_low = min_2w_low >= prev_4w_low

        print(f"  [{'通过' if cond_pos else '未过'}] 月线高低点分位 <= 40% | 分位={pos_ratio:.2%}, 区间=[{m_low:.2f}, {m_high:.2f}], 收盘={m_close:.2f}")
        print(f"  [{'通过' if cond_m_amp else '未过'}] 近3月收盘振幅 <= 30% | 振幅={m_amp:.2%}")
        print(f"  [{'通过' if cond_m_low else '未过'}] 月线近2月最低 >= 前第3月最低 | 近2月低={min_2m_low:.2f}, 前第3月低={m_t2['low']:.2f}")
        print(f"  [{'通过' if cond_w_low else '未过'}] 周线近2周最低 >= 前4周最低 | 近2周低={min_2w_low:.2f}, 前4周低={prev_4w_low:.2f}")

    # 2. 模型三（超跌底部_放量首站MA5）逐项检查
    pattern_matched = scanner.check_core_buy_signal(df_d)
    print(f"--- 2. 日线买点总判定: {pattern_matched or '无匹配'} ---")

    df = df_d.iloc[-40:].reset_index(drop=True)
    if len(df) < 25:
        print(f"  [未过] 窗口日线不足 | len={len(df)}(需>=25)")
        return

    t0 = df.iloc[-1]
    t1 = df.iloc[-2]
    t2 = df.iloc[-3]
    vol_ma5_t0 = df.iloc[-6:-1]["amount"].mean()

    items = [
        ("MA5 < MA20", bool(t0["MA5"] < t0["MA20"]), f"MA5={t0['MA5']:.3f}, MA20={t0['MA20']:.3f}"),
        ("close <= MA20 * 0.96", bool(t0["close"] <= t0["MA20"] * 0.96), f"close={t0['close']:.2f}, 阈值={t0['MA20']*0.96:.2f}"),
        ("昨日未站上MA5 (t1.close <= t1.MA5)", bool(t1["close"] <= t1["MA5"]), f"t1.close={t1['close']:.2f}, t1.MA5={t1['MA5']:.3f}"),
        ("今日首站MA5 (t0.close > t0.MA5)", bool(t0["close"] > t0["MA5"]), f"t0.close={t0['close']:.2f}, t0.MA5={t0['MA5']:.3f}"),
        ("今日涨幅 [1.5%, 5.0%]", bool(1.5 <= t0["pct_chg"] <= 5.0), f"t0.pct_chg={t0['pct_chg']:.2f}%"),
        ("昨日涨幅 > -1.0%", bool(t1["pct_chg"] > -1.0), f"t1.pct_chg={t1['pct_chg']:.2f}%"),
        ("成交额连增 t0 > t1 > t2", bool(t0["amount"] > t1["amount"] > t2["amount"]), f"t0={t0['amount']:.0f}, t1={t1['amount']:.0f}, t2={t2['amount']:.0f}"),
        ("今日成交额 >= 前5日均量*1.2", bool(t0["amount"] >= vol_ma5_t0 * 1.2), f"t0.amt={t0['amount']:.0f}, 阈值={vol_ma5_t0*1.2:.0f}"),
        ("DIF < -0.10", bool(t0["DIF"] < -0.10), f"DIF={t0['DIF']:.4f}"),
        ("DIF 拐头向上 t0 > t1", bool(t0["DIF"] > t1["DIF"]), f"t0.DIF={t0['DIF']:.4f}, t1.DIF={t1['DIF']:.4f}"),
        ("MACD柱连升 t0 > t1 > t2", bool(t0["MACD"] > t1["MACD"] > t2["MACD"]), f"t0={t0['MACD']:.4f}, t1={t1['MACD']:.4f}, t2={t2['MACD']:.4f}"),
        ("K < 35", bool(t0["K"] < 35), f"K={t0['K']:.2f}"),
        ("J > K > D", bool(t0["J"] > t0["K"] > t0["D"]), f"J={t0['J']:.2f}, K={t0['K']:.2f}, D={t0['D']:.2f}"),
        ("昨日未明显金叉 t1.J <= t1.D + 2.0", bool(t1["J"] <= t1["D"] + 2.0), f"t1.J={t1['J']:.2f}, t1.D+2={t1['D']+2.0:.2f}"),
    ]

    for label, ok, info in items:
        print(f"  [{'通过' if ok else '未过'}] {label:<36} | {info}")


def main():
    parser = argparse.ArgumentParser(description="独立诊断脚本：调用 a_stock_scanner 检查指定日期与标的")
    parser.add_argument("--date", default="20260721", help="回测/诊断日期 YYYYMMDD，默认 20260721")
    parser.add_argument("--codes", nargs="+", default=["002539"], help="股票代码列表，默认 002539")
    args = parser.parse_args()

    scanner.ensure_cache_dir()
    for code in args.codes:
        sym = str(code).strip().zfill(6)
        name = get_stock_name(sym)
        diagnose_one(sym, args.date, name)


if __name__ == "__main__":
    main()