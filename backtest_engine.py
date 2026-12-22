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
- StockData 每只股票只重采样一次月线收盘序列（month_closes），缓存成数组；
- 模型四只用 df_m 的 iloc[-1]/iloc[-12] 两个收盘价，故用缓存的月线收盘数组构造最小 df_m，
  完全跳过周线/月线重采样（周线对模型四无用）；
- 用 searchsorted 整数切片替代 boolean 掩码。
"""
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from stock_patterns import check_core_buy_signal, model_uptrend_pullback
from a_stock_scanner import calc_indicators, CACHE_DIR, BACKTEST_OUT_DIR, ensure_backtest_dir


# ==================== 数据层 ====================

class StockData:
    """单只股票的全量日线 + 预计算缓存（日期数组、月线收盘序列、每月序数）。"""
    __slots__ = ("symbol", "df", "dates_arr", "month_closes", "month_ordinal_arr", "min_month_ordinal")

    def __init__(self, symbol, df):
        self.symbol = symbol
        self.df = df
        self.dates_arr = df["date"].values.astype("datetime64[ns]")
        # 内存缓存（不落盘）：月线收盘序列，每只股票加载时只重采样这一次，之后所有交易日复用。
        # 模型四只需月线收盘，故仅缓存 close 一列，避免每个 (股票,日期) 都重采样周/月线。
        m = df.set_index("date")["close"].resample("ME").last().dropna()
        self.month_closes = m.values.astype(float)
        # 每行的"月序号"(year*12+month)，用于把某日快速定位到 month_closes 里的下标。
        dt = df["date"].dt
        self.month_ordinal_arr = (dt.year * 12 + dt.month).values.astype(np.int64)
        self.min_month_ordinal = int(self.month_ordinal_arr.min())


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
    """模型四快路径：跳过周/月线重采样，直接用缓存的月线收盘数组构造最小 df_m。

    依据：模型四 model_uptrend_pullback 只读 df_m 的两个值——
        df_m.iloc[-1]["close"]  （当月收盘 = 信号日收盘）
        df_m.iloc[-12]["close"] （12 个月前那根月线的收盘）
    且完全不用 df_w，所以无需构造完整月线 OHLC，也无需算周线。

    pos = 信号日所在月份的历史 0 基序号；pos<11 表示不足 12 根月线，等价于模型四内部
    len(df_m)<12 -> 未命中。m_now = 当月收盘 = 信号日收盘；m_12ago = month_closes[pos-11]
    = 11 个月前的月线收盘。构造的 df_m_min 只含 close 一列、长度 pos+1>=12，其
    iloc[-1]/iloc[-12] 取值与真实月线重采样完全一致。
    """
    pos = int(sd.month_ordinal_arr[cutoff]) - sd.min_month_ordinal
    if pos < 11:
        return None, ""
    m_now = float(sd.df["close"].iloc[cutoff])
    if m_now <= float(sd.month_closes[pos - 11]) * 1.02:
        return None, ""
    df_d = sd.df.iloc[: cutoff + 1]
    df_m_min = pd.DataFrame({"close": np.append(sd.month_closes[:pos], m_now)})
    return check_core_buy_signal(df_d, None, df_m_min, models=[model_uptrend_pullback])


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


def run_backtest(sds, dates, hold_days_list, model_filter=None, progress=True):
    """逐日扫描全市场，命中信号后按固定持有期记录交易。"""
    # "仙鹤" 即模型四：走 signal_as_of_model4 快路径；否则走全模型全重采样路径。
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


def run_backtest_tpsl(sds, dates, tp_pct, sl_pct, max_holds, model_filter=None, progress=True):
    """逐日扫描全市场，命中信号后按 TP/SL 出场规则记录交易（每个时间止损各记一笔）。"""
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
