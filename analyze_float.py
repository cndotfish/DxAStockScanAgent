"""
浮盈/浮亏路径分析（MFE/MAE）
============================
对已回测出的 N 天持有交易，逐笔计算买入后 N 个交易日内的：
- 最大浮盈% = 持有窗口内最高价 / 入场开盘价 - 1
- 最大浮亏% = 持有窗口内最低价 / 入场开盘价 - 1
- 达到最大浮盈/浮亏的交易日序号（0 = 入场当日）

用途：为后续止损/移动止损/时间止盈的设计提供数据（例如"典型最大浮亏 -8%、峰值多在
第 35 天出现"，就能据此定止损位与跟踪触发时点）。
"""
import os
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

CACHE_DIR = "kline_cache"
HOLD = 60
STOP_LEVELS = [-3, -5, -8, -10, -15]
TRAIL_X = [5, 10, 15, 20]   # 激活阈值：浮盈触及 X% 后启动移动止损
TRAIL_Y = [5, 8, 10, 15]    # 回撤幅度：从运行峰值回撤 Y% 离场


def load_ohlc(symbol):
    path = os.path.join(CACHE_DIR, f"{symbol}.pkl")
    if not os.path.exists(path):
        return None
    df = pd.read_pickle(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    return df


def compute_float(df, entry_date, hold):
    """返回单笔交易的浮盈浮亏路径指标；数据不足返回 None。"""
    dates = df["date"].values.astype("datetime64[ns]")
    pos = int(np.searchsorted(dates, np.datetime64(entry_date)))
    if pos + hold >= len(df):
        return None
    entry_open = float(df.iloc[pos]["open"])
    win = df.iloc[pos : pos + hold + 1]
    highs = win["high"].values
    lows = win["low"].values
    i_max = int(np.argmax(highs))
    i_min = int(np.argmin(lows))
    return {
        "max浮盈%": (highs[i_max] / entry_open - 1) * 100,
        "max浮亏%": (lows[i_min] / entry_open - 1) * 100,
        "达最大浮盈天数": i_max,
        "达最大浮亏天数": i_min,
        "最终收益%": (win["close"].iloc[-1] / entry_open - 1) * 100,
    }


def simulate_stop(df, entry_date, hold, stop_levels):
    """固定止损模拟：买入=入场开盘价，持有窗口内日线最低价首次触及止损价即离场，
    否则持有到 hold 天收盘。返回各止损位的收益(小数)与是否触发；数据不足返回 None。"""
    dates = df["date"].values.astype("datetime64[ns]")
    pos = int(np.searchsorted(dates, np.datetime64(entry_date)))
    if pos + hold >= len(df):
        return None
    entry_open = float(df.iloc[pos]["open"])
    win = df.iloc[pos : pos + hold + 1]
    lows = win["low"].values
    opens = win["open"].values
    closes = win["close"].values
    final_ret = float(closes[-1]) / entry_open - 1.0
    out = {"基准": final_ret}
    for lvl in stop_levels:
        stop_price = entry_open * (1 + lvl / 100.0)
        hit = np.where(lows <= stop_price)[0]
        if hit.size:
            i = int(hit[0])
            fill = min(float(opens[i]), stop_price)  # 跳空低开则按开盘价成交
            out[f"止损{lvl}"] = fill / entry_open - 1.0
            out[f"触发{lvl}"] = True
        else:
            out[f"止损{lvl}"] = final_ret
            out[f"触发{lvl}"] = False
    return out


def simulate_trailing(df, entry_date, hold, x_levels, y_levels):
    """移动止损模拟：浮盈首次触及 +X% 后启动，从运行峰值回撤 Y% 离场，
    否则持有到 hold 天收盘。返回各 (X,Y) 组合收益(小数)与是否触发；数据不足返回 None。"""
    dates = df["date"].values.astype("datetime64[ns]")
    pos = int(np.searchsorted(dates, np.datetime64(entry_date)))
    if pos + hold >= len(df):
        return None
    entry_open = float(df.iloc[pos]["open"])
    win = df.iloc[pos : pos + hold + 1]
    highs = win["high"].values
    lows = win["low"].values
    opens = win["open"].values
    closes = win["close"].values
    final_ret = float(closes[-1]) / entry_open - 1.0

    out = {"基准": final_ret}
    for x in x_levels:
        act_price = entry_open * (1 + x / 100.0)
        hit_act = np.where(highs >= act_price)[0]
        activate_idx = int(hit_act[0]) if hit_act.size else None
        for y in y_levels:
            key = f"T{x}_{y}"
            if activate_idx is None:
                out[key] = final_ret
                out[f"{key}_触发"] = False
                continue
            peak = float(highs[activate_idx])
            stopped = False
            exit_ret = final_ret
            for i in range(activate_idx, len(highs)):
                peak = max(peak, float(highs[i]))
                stop_price = peak * (1 - y / 100.0)
                if float(lows[i]) <= stop_price:
                    fill = min(float(opens[i]), stop_price)
                    exit_ret = fill / entry_open - 1.0
                    stopped = True
                    break
            out[key] = exit_ret
            out[f"{key}_触发"] = stopped
    return out


def _strat_stats(series):
    """策略层收益统计：胜率、平均收益、盈亏比（盈亏比=盈利和/亏损和，无亏损为 inf）。"""
    s = series.dropna()
    if s.empty:
        return {"胜率": np.nan, "平均收益": np.nan, "盈亏比": np.nan}
    wins = s[s > 0]
    losses = s[s < 0]
    gross_loss = -losses.sum()
    return {
        "胜率": (s > 0).mean(),
        "平均收益": s.mean(),
        "盈亏比": wins.sum() / gross_loss if gross_loss > 0 else np.inf,
    }


def _fmt_pf(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    if isinstance(x, float) and np.isinf(x):
        return "∞"
    return f"{x:.2f}"


def analyze_stop(stop_df, label):
    """固定止损模拟汇总：每种止损位 vs 基准(持有60天)。"""
    if stop_df is None or stop_df.empty:
        print("  无止损模拟数据")
        return
    print(f"\n--- {label} 固定止损模拟（买入=入场开盘，最低价触及即离场，否则持有60天）---")
    base = _strat_stats(stop_df["基准"])
    print(f"  {'策略':<18}{'触发率':>9}{'胜率':>9}{'平均收益':>11}{'盈亏比':>9}")
    print(f"  {'基准(持有60天)':<18}{'—':>9}{base['胜率']:>9.1%}{base['平均收益']:>11.2%}{_fmt_pf(base['盈亏比']):>9}")
    for lvl in STOP_LEVELS:
        col = f"止损{lvl}"
        trig = stop_df[f"触发{lvl}"].mean()
        st = _strat_stats(stop_df[col])
        print(f"  {'固定止损 '+str(lvl)+'%':<18}{trig:>9.1%}{st['胜率']:>9.1%}{st['平均收益']:>11.2%}{_fmt_pf(st['盈亏比']):>9}")

    print("  止损是否'救'了交易（被止损组的：止损收益 vs 若不止损持有60天收益）:")
    for lvl in STOP_LEVELS:
        col = f"止损{lvl}"
        mask = stop_df[f"触发{lvl}"]
        if mask.sum() == 0:
            continue
        stop_ret = stop_df.loc[mask, col].mean()
        hold_ret = stop_df.loc[mask, "基准"].mean()
        verdict = "止损更优" if stop_ret > hold_ret else "持有更优"
        print(f"    {lvl:>3}% 触发{mask.sum():>4}笔: 止损均收益 {stop_ret:>7.2%} | 不止损持有60天 {hold_ret:>7.2%} → {verdict}")


def analyze_trailing(trail_df, label):
    """移动止损模拟汇总：各 (激活阈值X, 回撤Y) 组合 vs 基准(持有60天)。"""
    if trail_df is None or trail_df.empty:
        print("  无移动止损模拟数据")
        return
    base = trail_df["基准"]
    bs = _strat_stats(base)
    print(f"\n--- {label} 移动止损模拟（浮盈触及X%后启动，从峰值回撤Y%离场）---")
    print(f"  基准: 胜率 {bs['胜率']:.1%}  平均收益 {bs['平均收益']:.2%}  盈亏比 {_fmt_pf(bs['盈亏比'])}  P5 {base.quantile(.05):.2%}")

    print("\n  平均收益% 矩阵（行=激活阈值X，列=回撤Y）：")
    print("    X\\Y  " + "".join(f"{y:>9}" for y in TRAIL_Y))
    for x in TRAIL_X:
        cells = "".join(f"{trail_df[f'T{x}_{y}'].mean():>9.2%}" for y in TRAIL_Y)
        print(f"    {x:>4}% " + cells)

    recs = []
    for x in TRAIL_X:
        for y in TRAIL_Y:
            s = trail_df[f"T{x}_{y}"]
            trig = trail_df[f"T{x}_{y}_触发"].mean()
            st = _strat_stats(s)
            recs.append({"X": x, "Y": y, "触发率": trig, "胜率": st["胜率"],
                         "平均收益": st["平均收益"], "盈亏比": st["盈亏比"], "P5": s.quantile(.05)})
    recs = pd.DataFrame(recs).sort_values("平均收益", ascending=False)
    print("\n  平均收益 Top5（vs 基准）：")
    for _, r in recs.head(5).iterrows():
        flag = "优于基准" if r["平均收益"] > bs["平均收益"] else "低于基准"
        print(f"    X={r['X']:>2}% Y={r['Y']:>2}%  触发率{r['触发率']:.1%}  胜率{r['胜率']:.1%}  "
              f"平均收益{r['平均收益']:.2%}  盈亏比{_fmt_pf(r['盈亏比'])}  P5 {r['P5']:.2%}  [{flag}]")


def analyze(detail_path, label):
    df = pd.read_excel(detail_path)
    df = df[df["持有天数"] == HOLD].copy()
    n = len(df)
    print(f"\n===== {label}：{HOLD}天持有，交易数 {n} =====")

    symbols = df["代码"].unique()
    cache = {}
    for s in tqdm(symbols, desc=f"加载{label}日线"):
        cache[s] = load_ohlc(s)

    rows = []
    stop_rows = []
    trail_rows = []
    for _, r in tqdm(df.iterrows(), total=n, desc=f"计算{label}浮盈浮亏"):
        sym = r["代码"]
        if cache.get(sym) is None:
            continue
        res = compute_float(cache[sym], r["入场日"], HOLD)
        if res is None:
            continue
        res["代码"] = sym
        rows.append(res)
        st = simulate_stop(cache[sym], r["入场日"], HOLD, STOP_LEVELS)
        if st is not None:
            st["代码"] = sym
            st["入场日"] = r["入场日"]
            stop_rows.append(st)
        tr = simulate_trailing(cache[sym], r["入场日"], HOLD, TRAIL_X, TRAIL_Y)
        if tr is not None:
            tr["代码"] = sym
            tr["入场日"] = r["入场日"]
            trail_rows.append(tr)

    res = pd.DataFrame(rows)
    stop_df = pd.DataFrame(stop_rows)
    trail_df = pd.DataFrame(trail_rows)
    print(f"有效计算 {len(res)} 笔\n")

    for col, name in [("max浮盈%", "最大浮盈"), ("max浮亏%", "最大浮亏")]:
        s = res[col]
        print(f"{name}%: 均值 {s.mean():.2f}  中位 {s.median():.2f}  "
              f"P10 {s.quantile(.10):.2f}  P25 {s.quantile(.25):.2f}  "
              f"P75 {s.quantile(.75):.2f}  P90 {s.quantile(.90):.2f}")

    for col, name in [("达最大浮盈天数", "达最大浮盈"), ("达最大浮亏天数", "达最大浮亏")]:
        s = res[col]
        print(f"{name}天数: 均值 {s.mean():.2f}  中位 {s.median():.2f}  "
              f"P25 {s.quantile(.25):.2f}  P75 {s.quantile(.75):.2f}")

    print("  浮亏曾跌破阈值比例:")
    for t in [-3, -5, -8, -10, -15, -20]:
        print(f"    < {t}%: {(res['max浮亏%'] < t).mean():.1%}")
    print("  浮盈曾触及阈值比例:")
    for t in [5, 8, 10, 15, 20, 30]:
        print(f"    > {t}%: {(res['max浮盈%'] > t).mean():.1%}")

    analyze_stop(stop_df, label)
    analyze_trailing(trail_df, label)

    out = f"backtest_outputs/浮盈浮亏_{label}_{HOLD}天.csv"
    res.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"  明细已导出: {out}")
    stop_out = f"backtest_outputs/止损模拟_{label}_{HOLD}天.csv"
    stop_df.to_csv(stop_out, index=False, encoding="utf-8-sig")
    print(f"  止损模拟明细已导出: {stop_out}")
    trail_out = f"backtest_outputs/移动止损_{label}_{HOLD}天.csv"
    trail_df.to_csv(trail_out, index=False, encoding="utf-8-sig")
    print(f"  移动止损明细已导出: {trail_out}")
    return res


if __name__ == "__main__":
    signal = analyze("backtest_outputs/回测明细_20240102_20261221.xlsx", "信号组")
    random = analyze("backtest_outputs/随机对照_20240102_20261221.xlsx", "随机组")
