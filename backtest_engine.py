"""
历史回测引擎
============
信号层复用 stock_patterns.check_core_buy_signal，通过"按日期截断日线"实现 as-of 信号；
出场层用缓存里的真实后续K线走完持仓；评估层对比信号组与随机对照组。

无未来函数约定（务必遵守）：
1. calc_indicators 在全量序列上算一次（MA/EMA/KDJ 只向后看），再按 date<=D 切片。
2. 周线/月线必须从"截断后"的日线现场重采样，不能先重采样再切（否则当前未走完月线会混入未来）。
3. 入场 = 信号日 D 的次日开盘；出场 = 后续真实K线。

性能优化：
- 用 searchsorted 整数切片替代 boolean 掩码；
- 模型四同样需要周线/月线完整 OHLC 与指标，统一走按日期截断后的现场重采样路径，
  避免只缓存月度收盘价导致的未来函数或指标缺失。
"""
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from stock_patterns import (
    check_core_buy_signal,
    model_uptrend_pullback,
    model_double_volume,
    precompute_model4_htf,
    check_model4_daily_signal,
    model4_htf_info,
    MODEL4_PATTERN_NAME,
    precompute_model2_htf,
    check_model2_daily_signal,
    model2_htf_info,
    MODEL2_PATTERN_NAME,
)
from a_stock_scanner import calc_indicators, CACHE_DIR, BACKTEST_OUT_DIR, ensure_backtest_dir


# ==================== 数据层 ====================

class StockData:
    """单只股票的全量日线与预计算缓存（日期数组、模型四/模型一二十大周期逐日预计算结果）。"""
    __slots__ = (
        "symbol", "df", "dates_arr",
        "htf_ok", "htf_pos12", "htf_dd12",
        "htf2_ok", "htf2_pos", "htf2_amp",
    )

    def __init__(self, symbol, df):
        self.symbol = symbol
        self.df = df
        self.dates_arr = df["date"].values.astype("datetime64[ns]")
        # 每只股票加载时一次性向量化预计算"截至每个交易日"的大周期结果，
        # 回测时按 cutoff 查表，避免逐日重复 resample + 指标计算。
        htf = precompute_model4_htf(df)
        self.htf_ok = htf["ok"]
        self.htf_pos12 = htf["pos12"]
        self.htf_dd12 = htf["dd12"]
        htf2 = precompute_model2_htf(df)
        self.htf2_ok = htf2["ok"]
        self.htf2_pos = htf2["pos"]
        self.htf2_amp = htf2["amp"]


def load_history(symbol):
    """读取单只股票全量日线缓存并补齐指标，返回按日期排序的 df_full，失败返回 None。"""
    path = os.path.join(CACHE_DIR, f"{symbol}.pkl")
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_pickle(path)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    df = calc_indicators(df)
    return df


def resample_htf(df_d):
    """从"截断后"的日线现场重采样周线/月线（逻辑照抄 fetch_qfq_daily_with_cache）。"""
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
    return df_w, df_m


def list_cached_symbols():
    """从缓存目录直接枚举股票代码（零网络请求）。"""
    if not os.path.isdir(CACHE_DIR):
        return []
    return sorted(f[:-4] for f in os.listdir(CACHE_DIR) if f.endswith(".pkl"))


def build_calendar(sds):
    """用所有股票日期的并集构建交易日历（DatetimeIndex）。"""
    if not sds:
        return pd.DatetimeIndex([])
    arr = np.concatenate([sd.dates_arr for sd in sds])
    return pd.to_datetime(np.unique(arr)).sort_values()


def build_market_regime(sds, dates, ma_period=60):
    """预计算全市场等权指数收盘与市场宽度（as-of 每日，无未来函数）。

    等权指数：每日全市场 pct_chg 等权累乘（起点 1000）。
    市场宽度：每日全市场 close > MA20 的占比。
    两者都只用当日及之前的数据（pct_chg 与 MA20 均已由 calc_indicators 因果计算）。

    返回 dict：
        close   : ndarray, 等权指数每日收盘（长度 = len(dates)）
        ma      : ndarray, 等权指数 rolling(ma_period) 均值（前 ma_period-1 天为 NaN）
        breadth : ndarray, 每日宽度占比
    """
    n = len(dates)
    if n == 0:
        return {"close": np.array([]), "ma": np.array([]), "breadth": np.array([])}
    dates_np = dates.values.astype("datetime64[ns]")

    sum_pct = np.zeros(n)
    cnt = np.zeros(n, dtype=np.int64)
    sum_above = np.zeros(n)
    cnt_above = np.zeros(n, dtype=np.int64)

    for sd in sds:
        d = sd.dates_arr
        pct = sd.df["pct_chg"].values
        close = sd.df["close"].values
        ma20 = sd.df["MA20"].values

        pos = np.searchsorted(dates_np, d)
        valid = pos < n
        safe_pos = np.where(valid, pos, 0)
        match = valid & (dates_np[safe_pos] == d)
        if not match.any():
            continue
        final_pos = pos[match]

        p = pct[match]
        good_pct = ~np.isnan(p)
        if good_pct.any():
            np.add.at(sum_pct, final_pos[good_pct], p[good_pct])
            np.add.at(cnt, final_pos[good_pct], 1)

        m20 = ma20[match]
        valid_ma = ~np.isnan(m20)
        if valid_ma.any():
            above = close[match] > m20
            np.add.at(sum_above, final_pos[above & valid_ma], 1.0)
            np.add.at(cnt_above, final_pos[valid_ma], 1)

    avg_pct = np.where(cnt > 0, sum_pct / np.maximum(cnt, 1), 0.0)
    close_idx = 1000.0 * np.cumprod(1.0 + avg_pct / 100.0)
    ma = pd.Series(close_idx).rolling(ma_period).mean().to_numpy()
    breadth = np.where(cnt_above > 0, sum_above / np.maximum(cnt_above, 1), 0.0)
    return {"close": close_idx, "ma": ma, "breadth": breadth}


def _cutoff(sd, D):
    """返回最后一条 date<=D 的行号（-1 表示无数据）。
    dates_arr 已按日期升序，用二分查找定位后 iloc 整数切片，避免 df[df.date<=D] 的逐行布尔比较。"""
    return int(np.searchsorted(sd.dates_arr, D.to_datetime64(), side="right")) - 1


# ==================== 信号层 ====================

def signal_as_of_full(sd, cutoff):
    """全模型路径：完整重采样周/月线后跑 check_core_buy_signal。"""
    if cutoff + 1 < 60:
        return None, ""
    df_d = sd.df.iloc[: cutoff + 1]
    df_w, df_m = resample_htf(df_d)
    return check_core_buy_signal(df_d, df_w, df_m)


def signal_as_of_model4(sd, cutoff):
    """模型四回测路径：大周期条件用预计算结果 O(1) 判断（等价于截断后重采样周/月线），
    命中大周期后再跑日线条件（只需最近90根日线，指标已由全量因果计算得出）。"""
    if cutoff + 1 < 60 or not sd.htf_ok[cutoff]:
        return None, ""
    df_90 = sd.df.iloc[max(0, cutoff - 89): cutoff + 1]
    if not check_model4_daily_signal(df_90):
        return None, ""
    info = model4_htf_info(sd.htf_pos12[cutoff], sd.htf_dd12[cutoff])
    return MODEL4_PATTERN_NAME, info


def signal_as_of_model4_slow(sd, cutoff):
    """模型四慢速参考路径（完整 resample 周/月线），用于校验快路径一致性。"""
    if cutoff + 1 < 60:
        return None, ""
    df_d = sd.df.iloc[: cutoff + 1]
    df_w, df_m = resample_htf(df_d)
    return check_core_buy_signal(df_d, df_w, df_m, models=[model_uptrend_pullback])


def signal_as_of_model2(sd, cutoff, min_amp=0.0):
    """模型二回测快路径：大周期条件用预计算结果 O(1) 判断（等价于截断后重采样周/月线），
    命中大周期后再跑日线条件（只需最近90根日线，指标已由全量因果计算得出）。
    min_amp: 近3月振幅下限（小数，如 0.10=10%），过滤掉横盘过死的股票。"""
    if cutoff + 1 < 60 or not sd.htf2_ok[cutoff]:
        return None, ""
    if sd.htf2_amp[cutoff] < min_amp:
        return None, ""
    df_90 = sd.df.iloc[max(0, cutoff - 89): cutoff + 1]
    if not check_model2_daily_signal(df_90):
        return None, ""
    info = model2_htf_info(sd.htf2_pos[cutoff], sd.htf2_amp[cutoff])
    return MODEL2_PATTERN_NAME, info


def signal_as_of_model2_slow(sd, cutoff):
    """模型二慢速参考路径（完整 resample 周/月线），用于校验快路径一致性。"""
    if cutoff + 1 < 60:
        return None, ""
    df_d = sd.df.iloc[: cutoff + 1]
    df_w, df_m = resample_htf(df_d)
    return check_core_buy_signal(df_d, df_w, df_m, models=[model_double_volume])


# ==================== 模拟层 ====================

def evaluate_entry(sd, cutoff, hold_days):
    """
    固定持有期模拟：信号日 D 次日开盘买入，持有 hold_days 个交易日后收盘卖出。
    返回单笔交易 dict，数据不足走完持有期时返回 None。
    """
    entry_pos = cutoff + 1
    exit_pos = entry_pos + hold_days
    n = len(sd.df)
    if entry_pos >= n or exit_pos >= n:
        return None
    entry_bar = sd.df.iloc[entry_pos]
    exit_bar = sd.df.iloc[exit_pos]
    ret = float(exit_bar["close"]) / float(entry_bar["open"]) - 1.0
    return {
        "代码": sd.symbol,
        "信号日": sd.df["date"].iloc[cutoff],
        "入场日": entry_bar["date"],
        "入场价": round(float(entry_bar["open"]), 2),
        "出场日": exit_bar["date"],
        "出场价": round(float(exit_bar["close"]), 2),
        "收益": round(ret, 4),
        "持有天数": hold_days,
    }


def evaluate_entry_tpsl(sd, cutoff, tp_pct, sl_pct, max_hold):
    """TP/SL 出场（大盈小亏）：信号日 D 次日开盘买入，持有窗口内：
    - 最低价触及止损价 → 止损离场（跳空低开按开盘价成交）
    - 最高价触及止盈价 → 止盈离场（跳空高开按开盘价成交）
    - 同一根K线两者都触及 → 止损优先（保守假设）
    - 否则持有到 max_hold 个交易日收盘（时间止损）
    数据不足以走完完整窗口且未触发止盈/止损时返回 None。
    """
    entry_pos = cutoff + 1
    n = len(sd.df)
    if entry_pos >= n:
        return None
    entry_bar = sd.df.iloc[entry_pos]
    entry_price = float(entry_bar["open"])
    tp_price = entry_price * (1 + tp_pct / 100.0)
    sl_price = entry_price * (1 - sl_pct / 100.0)

    scan_end = min(entry_pos + max_hold, n - 1)
    win = sd.df.iloc[entry_pos : scan_end + 1]
    lows = win["low"].values
    highs = win["high"].values
    opens = win["open"].values

    exit_type = None
    exit_pos = None
    exit_price = None
    for j in range(len(win)):
        if j == 0:          # A股 T+1：入场当日不可卖出，出场判断从次日起
            continue
        lo = float(lows[j])
        hi = float(highs[j])
        op = float(opens[j])
        if lo <= sl_price:          # 止损优先（保守）
            exit_type = "止损"
            exit_pos = entry_pos + j
            exit_price = min(op, sl_price)
            break
        if hi >= tp_price:
            exit_type = "止盈"
            exit_pos = entry_pos + j
            exit_price = max(op, tp_price)
            break

    if exit_type is None:
        if entry_pos + max_hold >= n:   # 数据不足走完完整窗口
            return None
        exit_type = "时间"
        exit_pos = entry_pos + max_hold
        exit_price = float(sd.df["close"].iloc[exit_pos])

    ret = exit_price / entry_price - 1.0
    return {
        "代码": sd.symbol,
        "信号日": sd.df["date"].iloc[cutoff],
        "入场日": entry_bar["date"],
        "入场价": round(entry_price, 2),
        "出场日": sd.df["date"].iloc[exit_pos],
        "出场价": round(exit_price, 2),
        "收益": round(ret, 4),
        "持有天数": exit_pos - entry_pos,
        "出场类型": exit_type,
    }


def evaluate_entry_model2(sd, cutoff, sl_pct=3.0, tp_pct=7.0, obs_days=3, max_hold=20,
                          entry_mode="close", exit_mode="fixed",
                          trend_close_gain_pct=4.0, trend_max_hold=40):
    """模型二专用出场：
    entry_mode="close"（默认）：信号日 D 尾盘（收盘价）买入；
    entry_mode="next_open"：信号日次日开盘价买入。
    exit_mode="fixed"（默认）：原固定三段出场；
    exit_mode="dual"：双模式出场 —— 首次盘中触及止盈时，若收盘仍 >= MA5 且收盘浮盈
        达到 trend_close_gain_pct(%)，则不卖出并转入趋势持有模式（收盘跌破 MA5 卖出，
        最长持有 trend_max_hold 天）；否则按原 +tp_pct% 止盈卖出。
    固定模式：买入后 T+1 起逐日扫描后续 K 线：
    - 止盈 +tp_pct%（盘中最高触及，跳空高开按开盘价成交）
    - 止损 -sl_pct%（收盘价浮亏触及，收盘价成交）
    - 3天无浮盈（持有 obs_days 个交易日盘中最高价从未超过买入价）→ 第 obs_days 日收盘卖
    - 最长持有 max_hold 个交易日 → 第 max_hold 日收盘卖
    同一根 K 线止损与止盈都触发时止损优先（保守）；浮盈口径 = 盘中最高价 > 买入价。
    数据不足以走完完整窗口且未触发止损/止盈时返回 None。
    """
    n = len(sd.df)
    if entry_mode == "close":
        entry_pos = cutoff
        if cutoff + 1 >= n:          # 尾盘买入，次日才可卖出（T+1），无次日数据则无法评估
            return None
        entry_bar = sd.df.iloc[entry_pos]
        entry_price = float(entry_bar["close"])     # 信号日尾盘（收盘价）买入
        scan_start = cutoff + 1
    elif entry_mode == "next_open":
        entry_pos = cutoff + 1
        if entry_pos + 1 >= n:       # 次日开盘买入，再次日才可卖出（T+1）
            return None
        entry_bar = sd.df.iloc[entry_pos]
        entry_price = float(entry_bar["open"])
        scan_start = entry_pos + 1
    else:
        raise ValueError(f"unknown entry_mode: {entry_mode}")

    sl_price = entry_price * (1 - sl_pct / 100.0)
    tp_price = entry_price * (1 + tp_pct / 100.0)

    if exit_mode == "dual":
        highs = sd.df["high"].to_numpy(dtype=float)
        opens = sd.df["open"].to_numpy(dtype=float)
        closes = sd.df["close"].to_numpy(dtype=float)
        ma5 = sd.df["MA5"].to_numpy(dtype=float)
        end = min(entry_pos + trend_max_hold, n - 1)
        ever_profit = False
        holding = False
        exit_type = None
        exit_pos = None
        exit_price = None
        max_profit = 0.0
        max_profit_pos = entry_pos
        for p in range(scan_start, end + 1):
            hi = float(highs[p])
            op = float(opens[p])
            cl = float(closes[p])
            profit_p = hi / entry_price - 1.0
            if profit_p > max_profit:
                max_profit = profit_p
                max_profit_pos = p
            if hi > entry_price:
                ever_profit = True
            if not holding:
                if cl <= sl_price:
                    exit_type, exit_pos, exit_price = "止损", p, cl
                    break
                if hi >= tp_price:
                    strong = (
                        (not np.isnan(ma5[p])) and cl >= ma5[p]
                        and (cl / entry_price - 1.0) * 100.0 >= trend_close_gain_pct
                    )
                    if strong:
                        holding = True
                        continue
                    exit_type, exit_pos, exit_price = "止盈", p, max(op, tp_price)
                    break
                if (p - entry_pos) >= obs_days and not ever_profit:
                    exit_type, exit_pos, exit_price = "时间(3天无浮盈)", p, cl
                    break
                if (p - entry_pos) >= max_hold:
                    exit_type, exit_pos, exit_price = "时间(20天上限)", p, cl
                    break
            else:
                if (not np.isnan(ma5[p])) and cl < ma5[p]:
                    exit_type, exit_pos, exit_price = "趋势模式破MA5", p, cl
                    break
                if (p - entry_pos) >= trend_max_hold:
                    exit_type, exit_pos, exit_price = f"趋势模式时间{trend_max_hold}天", p, cl
                    break
        if exit_type is None:
            # 窗口结束：趋势持有中按最后收盘价估值；未持有且数据不足则返回 None
            if holding:
                exit_type = "趋势持仓中"
                exit_pos = end
                exit_price = float(closes[end])
            elif entry_pos + max_hold >= n:
                return None
            else:
                exit_type = "时间(20天上限)"
                exit_pos = entry_pos + max_hold
                exit_price = float(closes[exit_pos])
    else:
        scan_end = min(entry_pos + max_hold, n - 1)
        win = sd.df.iloc[scan_start : scan_end + 1]
        highs = win["high"].values.astype(float)
        opens = win["open"].values.astype(float)
        closes = win["close"].values.astype(float)

        exit_type = None
        exit_pos = None
        exit_price = None
        max_profit = 0.0
        max_profit_pos = entry_pos
        ever_profit = False

        for j in range(len(win)):    # j=0 → 买入次日
            hi = float(highs[j])
            op = float(opens[j])
            cl = float(closes[j])

            profit_j = hi / entry_price - 1.0
            if profit_j > max_profit:
                max_profit = profit_j
                max_profit_pos = scan_start + j

            if hi > entry_price:
                ever_profit = True

            if cl <= sl_price:          # 止损优先（保守）：收盘浮亏 -sl_pct%
                exit_type = "止损"
                exit_pos = scan_start + j
                exit_price = cl
                break

            if hi >= tp_price:
                exit_type = "止盈"
                exit_pos = scan_start + j
                exit_price = max(op, tp_price)
                break

            if j >= obs_days - 1 and not ever_profit:
                exit_type = "时间(3天无浮盈)"
                exit_pos = scan_start + j
                exit_price = cl
                break

        if exit_type is None:
            if entry_pos + max_hold >= n:   # 数据不足走完完整窗口
                return None
            exit_type = "时间(20天上限)"
            exit_pos = entry_pos + max_hold
            exit_price = float(sd.df["close"].iloc[exit_pos])

    ret = exit_price / entry_price - 1.0
    return {
        "代码": sd.symbol,
        "信号日": sd.df["date"].iloc[cutoff],
        "入场日": entry_bar["date"],
        "入场价": round(entry_price, 2),
        "出场日": sd.df["date"].iloc[exit_pos],
        "出场价": round(exit_price, 2),
        "持有天数": exit_pos - entry_pos,
        "最高浮盈": round(max_profit, 4),
        "最高浮盈日期": sd.df["date"].iloc[max_profit_pos],
        "收益": round(ret, 4),
        "出场类型": exit_type,
    }

def run_backtest(sds, dates, hold_days_list, model_filter=None, progress=True):
    """逐日扫描全市场，命中信号后按固定持有期记录交易。"""
    # "仙鹤" 即模型四：走 signal_as_of_model4（只跑模型四但同样完整重采样周/月线）；
    # 否则走全模型路径。
    use_m4 = bool(model_filter and "仙鹤" in model_filter)
    sig_fn = signal_as_of_model4 if use_m4 else signal_as_of_full
    trades = []
    it = tqdm(dates, desc="回测扫描") if progress else dates
    for D in it:
        for sd in sds:
            cutoff = _cutoff(sd, D)
            if cutoff + 1 < 60:
                continue
            pattern, info = sig_fn(sd, cutoff)
            if not pattern:
                continue
            if model_filter and model_filter not in pattern:
                continue
            for N in hold_days_list:
                t = evaluate_entry(sd, cutoff, N)
                if t is not None:
                    t["模型"] = pattern
                    t["大周期"] = info
                    trades.append(t)
    return pd.DataFrame(trades)


def random_baseline(sds, dates, hold_days_list, n_samples, seed=0):
    """随机对照：同一股票池、同一交易日历，随机 (股票, 日期, 持有期)，套相同出场规则。"""
    rng = np.random.default_rng(seed)
    if not sds:
        return pd.DataFrame()
    date_arr = np.array(dates)
    hold_arr = np.array(hold_days_list)
    rows = []
    attempts = 0
    while len(rows) < n_samples and attempts < n_samples * 20:
        attempts += 1
        sd = sds[int(rng.integers(0, len(sds)))]
        D = date_arr[int(rng.integers(0, len(date_arr)))]
        cutoff = int(np.searchsorted(sd.dates_arr, D, side="right")) - 1
        if cutoff + 1 < 60:
            continue
        N = int(rng.choice(hold_arr))
        t = evaluate_entry(sd, cutoff, N)
        if t is not None:
            t["模型"] = "随机对照"
            rows.append(t)
    return pd.DataFrame(rows)


def run_backtest_tpsl(sds, dates, tp_pct, sl_pct, max_holds, model_filter=None, progress=True, market_allow=None):
    """逐日扫描全市场，命中信号后按 TP/SL 出场规则记录交易（每个时间止损各记一笔）。

    market_allow: 与 dates 等长的布尔数组，为 True 的交易日才扫描信号；
                  用于市场环境过滤（弱市不开仓），None 表示不过滤。
    """
    use_m4 = bool(model_filter and "仙鹤" in model_filter)
    sig_fn = signal_as_of_model4 if use_m4 else signal_as_of_full
    trades = []
    it = tqdm(dates, desc="回测扫描") if progress else dates
    for di, D in enumerate(it):
        if market_allow is not None and not market_allow[di]:
            continue
        for sd in sds:
            cutoff = _cutoff(sd, D)
            if cutoff + 1 < 60:
                continue
            pattern, info = sig_fn(sd, cutoff)
            if not pattern:
                continue
            if model_filter and model_filter not in pattern:
                continue
            for mh in max_holds:
                t = evaluate_entry_tpsl(sd, cutoff, tp_pct, sl_pct, mh)
                if t is not None:
                    t["模型"] = pattern
                    t["大周期"] = info
                    t["时间止损"] = mh
                    trades.append(t)
    return pd.DataFrame(trades)


def random_baseline_tpsl(sds, dates, tp_pct, sl_pct, max_holds, n_samples, seed=0):
    """随机对照（TP/SL 出场）：随机 (股票, 日期, 时间止损)，套相同出场规则。"""
    rng = np.random.default_rng(seed)
    if not sds:
        return pd.DataFrame()
    date_arr = np.array(dates)
    hold_arr = np.array(max_holds)
    rows = []
    attempts = 0
    while len(rows) < n_samples and attempts < n_samples * 20:
        attempts += 1
        sd = sds[int(rng.integers(0, len(sds)))]
        D = date_arr[int(rng.integers(0, len(date_arr)))]
        cutoff = int(np.searchsorted(sd.dates_arr, D, side="right")) - 1
        if cutoff + 1 < 60:
            continue
        mh = int(rng.choice(hold_arr))
        t = evaluate_entry_tpsl(sd, cutoff, tp_pct, sl_pct, mh)
        if t is not None:
            t["模型"] = "随机对照"
            t["时间止损"] = mh
            rows.append(t)
    return pd.DataFrame(rows)


# ==================== 评估层 ====================

def _core_stats(df):
    if df is None or df.empty:
        return {"样本数": 0, "胜率": np.nan, "平均收益": np.nan, "中位数收益": np.nan}
    r = df["收益"]
    return {
        "样本数": len(r),
        "胜率": (r > 0).mean(),
        "平均收益": r.mean(),
        "中位数收益": r.median(),
    }


def compare(signal_trades, random_trades):
    """信号组 vs 随机组核心指标对照表。"""
    return pd.DataFrame({"信号组": _core_stats(signal_trades), "随机组": _core_stats(random_trades)})


def summarize(trades):
    """返回 (stats_dict, by_hold_df, by_model_df)。"""
    if trades is None or trades.empty:
        return {}, pd.DataFrame(), pd.DataFrame()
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
        "盈亏比": wins.sum() / gross_loss if gross_loss > 0 else np.inf,
        "最大单笔盈利": r.max(),
        "最大单笔亏损": r.min(),
    }
    by_hold = (
        trades.groupby("持有天数")["收益"]
        .agg(样本数="count", 胜率=lambda s: (s > 0).mean(), 平均收益="mean", 中位数="median")
        .reset_index()
    )
    by_model = (
        trades.groupby("模型")["收益"]
        .agg(样本数="count", 胜率=lambda s: (s > 0).mean(), 平均收益="mean", 中位数="median")
        .reset_index()
    )
    return stats, by_hold, by_model


def summarize_tpsl(trades):
    """TP/SL 出场汇总：返回 (stats_dict, by_type_df)。"""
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
        "盈亏比": wins.sum() / gross_loss if gross_loss > 0 else np.inf,
        "最大单笔盈利": r.max(),
        "最大单笔亏损": r.min(),
    }
    by_type = (
        trades.groupby("出场类型")["收益"]
        .agg(样本数="count", 胜率=lambda s: (s > 0).mean(), 平均收益="mean", 中位数="median")
        .reset_index()
    )
    return stats, by_type
