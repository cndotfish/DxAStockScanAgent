"""
选股模式模块
=============
所有与"买点模型"相关的条件判断都集中在这里，
修改选股策略时只需改这个文件，不影响主流程代码。
"""
import numpy as np
import pandas as pd


# ==================== 模型四大周期配置 ====================
# 阈值集中在此，便于回测时做消融和调参。
MODEL4_HTF_CONFIG = {
    "min_month_bars": 20,       # 月线至少20根（MA20）
    "min_week_bars": 60,        # 周线至少60根（MA60）
    "monthly_dd_min": -0.25,    # 距12个月高点回撤不超过25%
    "monthly_pos_min": 0.50,    # 12个月区间分位不低于50%
    "use_monthly_dd": True,
    "use_week_dif_pos": True,
    "use_week_kdj_cross": False,  # 可选：周线KDJ低位金叉
    "use_low_hold": False,        # 可选：回调低点不破前低
}


# ==================== 模型二配置 ====================
# 模型二专用大周期/日线健康度配置（与模型一共用条件隔离）。
MODEL2_HTF_CONFIG = {
    # 月线低点规则："legacy"=原共享规则(近2月不破前第3月低)；
    # "month_over_month"=方案A：本月低点 >= 上月低点（本月不再创新低）。
    "monthly_low_mode": "month_over_month",
}

MODEL2_DAILY_CONFIG = {
    "t2_vol20_max": 3.0,        # T2成交额 <= 20日均额 * 3.0（放量不过热）
    "t0_vol_ma5_max": 1.4,      # T0成交额 <= vol_ma5_t2 * 1.4（缩量回到放量前基准）
    "pre5_range_max": 0.07,     # T2前5日区间振幅 <= 7%（前期横盘收敛）
    "t0_amp_max": 0.04,         # T0振幅 (high-low)/close <= 4%（回踩日安静）
}


def calc_htf_indicators(df):
    """对周线/月线计算 MA5/10/20/30/60、MACD、KDJ（全部只向后看，无未来函数）。"""
    if df is None or df.empty:
        return df
    df = df.copy().reset_index(drop=True)
    for n in (5, 10, 20, 30, 60):
        df[f"MA{n}"] = df["close"].rolling(n).mean()

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["DIF"] = ema12 - ema26
    df["DEA"] = df["DIF"].ewm(span=9, adjust=False).mean()
    df["MACD"] = (df["DIF"] - df["DEA"]) * 2

    low9 = df["low"].rolling(9).min()
    high9 = df["high"].rolling(9).max()
    denom = (high9 - low9).replace(0, pd.NA)
    rsv = ((df["close"] - low9) / denom * 100).astype(float)
    df["K"] = rsv.ewm(com=2, adjust=False).mean()
    df["D"] = df["K"].ewm(com=2, adjust=False).mean()
    df["J"] = 3 * df["K"] - 2 * df["D"]
    return df


def check_model4_htf(df_w, df_m, config=None):
    """
    模型四大周期条件：
    月线：MA5>MA10>MA20 且 MA10/MA20 上行；收盘不低于 MA20*0.95；
          12个月分位>=50%、回撤<=25%；DIF>DEA、DIF>0、MACD>0。
    周线：MA20>MA30>MA60；MA30 较4周前上行；收盘>MA60 且 >=MA30*0.95；
          MACD 绿柱缩短（当前>上周）；DIF>0；可选 KDJ 低位金叉/低点不破前低。
    返回 (is_passed, info_str)。
    """
    cfg = {**MODEL4_HTF_CONFIG, **(config or {})}
    if df_m is None or df_w is None:
        return False, ""
    if len(df_m) < cfg["min_month_bars"] or len(df_w) < cfg["min_week_bars"]:
        return False, ""

    m = calc_htf_indicators(df_m)
    w = calc_htf_indicators(df_w)
    ml, mp = m.iloc[-1], m.iloc[-2]
    wl, wp = w.iloc[-1], w.iloc[-2]

    # ---------- 月线趋势 ----------
    if pd.isna(ml["MA5"]) or pd.isna(ml["MA10"]) or pd.isna(ml["MA20"]):
        return False, ""
    if not (ml["MA5"] > ml["MA10"] > ml["MA20"]):
        return False, ""
    if not (ml["MA10"] > mp["MA10"] and ml["MA20"] > mp["MA20"]):
        return False, ""
    if ml["close"] < ml["MA20"] * 0.95:
        return False, ""

    # 12个月分位与回撤
    look12 = m.iloc[-12:]
    high12, low12 = look12["high"].max(), look12["low"].min()
    if high12 <= low12:
        return False, ""
    pos12 = (ml["close"] - low12) / (high12 - low12)
    dd12 = ml["close"] / high12 - 1.0
    if pos12 < cfg["monthly_pos_min"]:
        return False, ""
    if cfg["use_monthly_dd"] and dd12 < cfg["monthly_dd_min"]:
        return False, ""

    # ---------- 月线动能 ----------
    if not (ml["DIF"] > ml["DEA"] and ml["DIF"] > 0 and ml["MACD"] > 0):
        return False, ""

    # ---------- 周线中长期趋势 ----------
    if pd.isna(wl["MA20"]) or pd.isna(wl["MA30"]) or pd.isna(wl["MA60"]):
        return False, ""
    if not (wl["MA20"] > wl["MA30"] > wl["MA60"]):
        return False, ""
    if not (wl["MA30"] > w.iloc[-5]["MA30"]):
        return False, ""
    if wl["close"] <= wl["MA60"]:
        return False, ""
    if wl["close"] < wl["MA30"] * 0.95:
        return False, ""

    # ---------- 周线回调确认 ----------
    if not (wl["MACD"] > wp["MACD"]):
        return False, ""
    if cfg["use_week_dif_pos"] and wl["DIF"] <= 0:
        return False, ""

    if cfg["use_week_kdj_cross"]:
        if not (wl["K"] > wl["D"] and wp["K"] <= wp["D"] and wl["K"] < 50):
            return False, ""

    if cfg["use_low_hold"]:
        prev_low = w.iloc[-12:-4]["low"].min()
        recent_low = w.iloc[-4:]["low"].min()
        if recent_low < prev_low * 0.97:
            return False, ""

    info = model4_htf_info(pos12, dd12)
    return True, info


def model4_htf_info(pos12, dd12):
    return (
        f"月线:MA5>MA10>MA20,DIF>DEA>0,12M分位{pos12:.1%},回撤{dd12:.1%}; "
        f"周线:MA20>MA30>MA60,MA30上行,绿柱缩短"
    )


# -------- 模型四大周期向量化预计算（供回测快路径使用） --------

def _full_period_bars(df_d, codes):
    """按周期分组代码聚合完整周/月 K 线（与 resample 口径一致）。"""
    return (
        df_d.groupby(codes, sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            amount=("amount", "sum"),
        )
        .reset_index(drop=True)
    )


def _ma_partial_arrays(idx, close, full_ind, cs, n):
    """当前未走完周期+历史完整周期的 MA_n 末值，以及上一完整周期的 MA_n。"""
    cur = np.full(len(idx), np.nan, dtype=float)
    mask = idx >= (n - 1)
    if mask.any():
        k = idx[mask]
        cur[mask] = (cs[k] - cs[k - (n - 1)] + close[mask]) / n
    prev = np.full(len(idx), np.nan, dtype=float)
    mask_p = idx >= 1
    if mask_p.any():
        prev[mask_p] = full_ind[f"MA{n}"].to_numpy(dtype=float)[idx[mask_p] - 1]
    return cur, prev


def _ema_partial_arrays(idx, close, full_ind):
    """用上一完整周期的 EMA/DEA 递推得到当前未走完周期的 DIF/DEA/MACD。"""
    c = full_ind["close"].to_numpy(dtype=float)
    e12_full = pd.Series(c).ewm(span=12, adjust=False).mean().to_numpy(dtype=float)
    e26_full = pd.Series(c).ewm(span=26, adjust=False).mean().to_numpy(dtype=float)
    dea_full = full_ind["DEA"].to_numpy(dtype=float)
    macd_full = full_ind["MACD"].to_numpy(dtype=float)

    has_prev = idx > 0
    kp = np.maximum(idx - 1, 0)
    p12, p26 = e12_full[kp], e26_full[kp]
    e12 = np.where(has_prev, p12 + (2 / 13) * (close - p12), close)
    e26 = np.where(has_prev, p26 + (2 / 27) * (close - p26), close)
    dif = e12 - e26
    pdea = dea_full[kp]
    dea = np.where(has_prev, pdea + 0.2 * (dif - pdea), dif)
    macd = 2 * (dif - dea)
    prev_macd = np.where(has_prev, macd_full[kp], np.nan)
    return dif, dea, macd, prev_macd


def _kdj_partial_arrays(idx, close, part_high, part_low, full_ind):
    """递推当前未走完周期的 K/D，以及上一完整周期的 K/D。"""
    fh = full_ind["high"].to_numpy(dtype=float)
    fl = full_ind["low"].to_numpy(dtype=float)
    fk = full_ind["K"].to_numpy(dtype=float)
    fd = full_ind["D"].to_numpy(dtype=float)
    rmax8 = pd.Series(fh).rolling(8).max().to_numpy(dtype=float)
    rmin8 = pd.Series(fl).rolling(8).min().to_numpy(dtype=float)

    n = len(idx)
    has9 = idx >= 8
    kp = np.maximum(idx - 1, 0)
    h9 = np.full(n, np.nan, dtype=float)
    l9 = np.full(n, np.nan, dtype=float)
    if has9.any():
        h9[has9] = np.maximum(rmax8[kp[has9]], part_high[has9])
        l9[has9] = np.minimum(rmin8[kp[has9]], part_low[has9])
    rsv = np.full(n, np.nan, dtype=float)
    ok9 = has9 & (h9 > l9)
    if ok9.any():
        rsv[ok9] = (close[ok9] - l9[ok9]) / (h9[ok9] - l9[ok9]) * 100.0

    prev_k = np.full(n, np.nan, dtype=float)
    prev_d = np.full(n, np.nan, dtype=float)
    hp = idx > 0
    if hp.any():
        prev_k[hp] = fk[kp[hp]]
        prev_d[hp] = fd[kp[hp]]
    alpha = 1.0 / 3.0
    k = np.where(hp, prev_k + alpha * (rsv - prev_k), rsv)
    d = np.where(hp, prev_d + alpha * (k - prev_d), k)
    return k, d, prev_k, prev_d


def precompute_model4_htf(df_d, config=None):
    """
    对每根日线预计算"截至该日"的模型四大周期条件结果（O(1) 查表，避免回测重复 resample）。
    完全等价于用 truncate 后的日线现场重采样周/月线再调用 check_model4_htf；
    当前未走完的周/月线 K 线及 MA/MACD/KDJ 由上一完整周期递推得到，不含未来数据。
    返回 dict: {"ok": bool[n], "pos12": float[n], "dd12": float[n]}
    """
    cfg = {**MODEL4_HTF_CONFIG, **(config or {})}
    n = len(df_d)
    ok = np.zeros(n, dtype=bool)
    pos_arr = np.full(n, np.nan, dtype=float)
    dd_arr = np.full(n, np.nan, dtype=float)
    if n == 0:
        return {"ok": ok, "pos12": pos_arr, "dd12": dd_arr}

    close = df_d["close"].to_numpy(dtype=float)
    dt = pd.to_datetime(df_d["date"]).dt

    # ---------- 月线 ----------
    m_vals = dt.to_period("M").astype(np.int64).to_numpy()
    _, m_idx = np.unique(m_vals, return_inverse=True)
    m_idx = m_idx.astype(np.int64)
    m_full = _full_period_bars(df_d, m_idx)
    m_ind = calc_htf_indicators(m_full)
    m_cs = np.concatenate(([0.0], np.cumsum(m_full["close"].to_numpy(dtype=float))))

    m_ma5, _ = _ma_partial_arrays(m_idx, close, m_ind, m_cs, 5)
    m_ma10, m_ma10_prev = _ma_partial_arrays(m_idx, close, m_ind, m_cs, 10)
    m_ma20, m_ma20_prev = _ma_partial_arrays(m_idx, close, m_ind, m_cs, 20)

    mg = df_d.groupby(m_idx, sort=False)
    m_ph = mg["high"].cummax().to_numpy(dtype=float)
    m_pl = mg["low"].cummin().to_numpy(dtype=float)
    rmax11 = pd.Series(m_full["high"].to_numpy(dtype=float)).rolling(11).max().to_numpy(dtype=float)
    rmin11 = pd.Series(m_full["low"].to_numpy(dtype=float)).rolling(11).min().to_numpy(dtype=float)
    has11 = m_idx >= 11
    kp_m = np.maximum(m_idx - 1, 0)
    h12 = np.full(n, np.nan, dtype=float)
    l12 = np.full(n, np.nan, dtype=float)
    if has11.any():
        h12[has11] = np.maximum(rmax11[kp_m[has11]], m_ph[has11])
        l12[has11] = np.minimum(rmin11[kp_m[has11]], m_pl[has11])
    pos12 = np.where(h12 > l12, (close - l12) / (h12 - l12), np.nan)
    dd12 = np.where(h12 > 0, close / h12 - 1.0, np.nan)
    pos_arr, dd_arr = pos12, dd12

    m_dif, m_dea, m_macd, _ = _ema_partial_arrays(m_idx, close, m_ind)
    m_valid = m_idx >= (cfg["min_month_bars"] - 1)
    ok_m = (
        m_valid
        & (m_ma5 > m_ma10)
        & (m_ma10 > m_ma20)
        & (m_ma10 > m_ma10_prev)
        & (m_ma20 > m_ma20_prev)
        & (close >= m_ma20 * 0.95)
        & (pos12 >= cfg["monthly_pos_min"])
        & (m_dif > m_dea)
        & (m_dif > 0)
        & (m_macd > 0)
    )
    if cfg["use_monthly_dd"]:
        ok_m &= dd12 >= cfg["monthly_dd_min"]

    # ---------- 周线 ----------
    w_vals = dt.to_period("W-FRI").astype(np.int64).to_numpy()
    _, w_idx = np.unique(w_vals, return_inverse=True)
    w_idx = w_idx.astype(np.int64)
    w_full = _full_period_bars(df_d, w_idx)
    w_ind = calc_htf_indicators(w_full)
    w_cs = np.concatenate(([0.0], np.cumsum(w_full["close"].to_numpy(dtype=float))))

    w_ma20, _ = _ma_partial_arrays(w_idx, close, w_ind, w_cs, 20)
    w_ma30, _ = _ma_partial_arrays(w_idx, close, w_ind, w_cs, 30)
    w_ma60, _ = _ma_partial_arrays(w_idx, close, w_ind, w_cs, 60)
    wma30_4ago = np.full(n, np.nan, dtype=float)
    has4 = w_idx >= 4
    if has4.any():
        wma30_4ago[has4] = w_ind["MA30"].to_numpy(dtype=float)[w_idx[has4] - 4]

    wg = df_d.groupby(w_idx, sort=False)
    w_ph = wg["high"].cummax().to_numpy(dtype=float)
    w_pl = wg["low"].cummin().to_numpy(dtype=float)

    w_dif, w_dea, w_macd, w_macd_prev = _ema_partial_arrays(w_idx, close, w_ind)
    w_valid = w_idx >= (cfg["min_week_bars"] - 1)
    ok_w = (
        w_valid
        & (w_ma20 > w_ma30)
        & (w_ma30 > w_ma60)
        & (w_ma30 > wma30_4ago)
        & (close > w_ma60)
        & (close >= w_ma30 * 0.95)
        & (w_macd > w_macd_prev)
    )
    if cfg["use_week_dif_pos"]:
        ok_w &= w_dif > 0

    if cfg["use_week_kdj_cross"]:
        wk, wd, pwk, pwd = _kdj_partial_arrays(w_idx, close, w_ph, w_pl, w_ind)
        ok_w &= (wk > wd) & (pwk <= pwd) & (wk < 50)

    if cfg["use_low_hold"]:
        f_low = w_full["low"].to_numpy(dtype=float)
        rmin3 = pd.Series(f_low).rolling(3).min().to_numpy(dtype=float)
        rmin8 = pd.Series(f_low).rolling(8).min().to_numpy(dtype=float)
        has_hold = w_idx >= 11
        recent = np.full(n, np.nan, dtype=float)
        prevl = np.full(n, np.nan, dtype=float)
        if has_hold.any():
            kp_h = w_idx[has_hold]
            recent[has_hold] = np.minimum(rmin3[kp_h - 1], w_pl[has_hold])
            prevl[has_hold] = rmin8[kp_h - 4]
        ok_w &= has_hold & (recent >= prevl * 0.97)

    ok = ok_m & ok_w
    return {"ok": ok, "pos12": pos_arr, "dd12": dd_arr}


def precompute_model12_htf(df_d):
    """对每根日线预计算"截至该日"的模型一/二大周期条件（check_monthly_and_weekly），
    完全等价于用截断后日线现场重采样周/月线再调用 check_monthly_and_weekly，不含未来数据。
    返回 dict: {"ok": bool[n], "pos": float[n], "amp": float[n]}
    """
    n = len(df_d)
    ok = np.zeros(n, dtype=bool)
    pos_arr = np.full(n, np.nan, dtype=float)
    amp_arr = np.full(n, np.nan, dtype=float)
    if n == 0:
        return {"ok": ok, "pos": pos_arr, "amp": amp_arr}

    close = df_d["close"].to_numpy(dtype=float)
    dt = pd.to_datetime(df_d["date"]).dt

    # ---------- 月线 ----------
    m_vals = dt.to_period("M").astype(np.int64).to_numpy()
    _, m_idx = np.unique(m_vals, return_inverse=True)
    m_idx = m_idx.astype(np.int64)
    m_full = _full_period_bars(df_d, m_idx)
    m_full_high = m_full["high"].to_numpy(dtype=float)
    m_full_low = m_full["low"].to_numpy(dtype=float)
    m_full_close = m_full["close"].to_numpy(dtype=float)

    mg = df_d.groupby(m_idx, sort=False)
    m_ph = mg["high"].cummax().to_numpy(dtype=float)
    m_pl = mg["low"].cummin().to_numpy(dtype=float)

    # 最近12个月高低点（含当前未走完月）：11个完整月 + 当前月
    rmax11 = pd.Series(m_full_high).rolling(11, min_periods=1).max().to_numpy(dtype=float)
    rmin11 = pd.Series(m_full_low).rolling(11, min_periods=1).min().to_numpy(dtype=float)
    kp_m = np.maximum(m_idx - 1, 0)
    h12 = np.where(m_idx >= 1, np.maximum(rmax11[kp_m], m_ph), m_ph)
    l12 = np.where(m_idx >= 1, np.minimum(rmin11[kp_m], m_pl), m_pl)
    pos12 = np.where(h12 > l12, (close - l12) / (h12 - l12), np.nan)
    pos_arr = pos12

    # 近3月振幅：当前月收盘=日线收盘，前两月用完整月收盘
    has3m = m_idx >= 2
    c1 = np.full(n, np.nan, dtype=float)
    c2 = np.full(n, np.nan, dtype=float)
    if has3m.any():
        c1[has3m] = m_full_close[kp_m[has3m]]
        c2[has3m] = m_full_close[np.maximum(kp_m[has3m] - 1, 0)]
    c_hi = np.maximum(np.maximum(close, c1), c2)
    c_lo = np.minimum(np.minimum(close, c1), c2)
    amp = np.where(c_lo > 0, (c_hi - c_lo) / c_lo, np.nan)
    amp_arr = amp

    # 月线近2月不破前第3月低：min(m_t0.low, m_t1.low) >= m_t2.low
    t1_low = np.full(n, np.nan, dtype=float)
    t2_low = np.full(n, np.nan, dtype=float)
    if has3m.any():
        t1_low[has3m] = m_full_low[kp_m[has3m]]
        t2_low[has3m] = m_full_low[np.maximum(kp_m[has3m] - 1, 0)]
    m_low_ok = np.minimum(m_pl, t1_low) >= t2_low

    # ---------- 周线 ----------
    w_vals = dt.to_period("W-FRI").astype(np.int64).to_numpy()
    _, w_idx = np.unique(w_vals, return_inverse=True)
    w_idx = w_idx.astype(np.int64)
    w_full = _full_period_bars(df_d, w_idx)
    w_full_low = w_full["low"].to_numpy(dtype=float)

    wg = df_d.groupby(w_idx, sort=False)
    w_pl = wg["low"].cummin().to_numpy(dtype=float)

    # 近2周不破前4周低：min(当前周, 上周) >= 前4周最低
    rmin4w = pd.Series(w_full_low).rolling(4, min_periods=1).min().to_numpy(dtype=float)
    kp_w = np.maximum(w_idx - 1, 0)
    prev4 = rmin4w[np.maximum(w_idx - 2, 0)]
    last2 = np.minimum(w_pl, w_full_low[kp_w])
    w_ok = last2 >= prev4

    ok = (
        (m_idx >= 5)
        & (w_idx >= 7)
        & (pos12 <= 0.40)
        & (amp <= 0.30)
        & m_low_ok
        & w_ok
    )
    return {"ok": ok, "pos": pos_arr, "amp": amp_arr}


def precompute_model2_htf(df_d, config=None):
    """模型二专用大周期预计算（与 precompute_model12_htf 隔离，不改模型一共享规则）。
    默认月线低点规则为方案A：本月低点 >= 上月低点（本月不再创新低）。
    返回 dict: {"ok": bool[n], "pos": float[n], "amp": float[n]}
    """
    cfg = {**MODEL2_HTF_CONFIG, **(config or {})}
    mode = cfg["monthly_low_mode"]
    n = len(df_d)
    ok = np.zeros(n, dtype=bool)
    pos_arr = np.full(n, np.nan, dtype=float)
    amp_arr = np.full(n, np.nan, dtype=float)
    if n == 0:
        return {"ok": ok, "pos": pos_arr, "amp": amp_arr}

    close = df_d["close"].to_numpy(dtype=float)
    dt = pd.to_datetime(df_d["date"]).dt

    # ---------- 月线 ----------
    m_vals = dt.to_period("M").astype(np.int64).to_numpy()
    _, m_idx = np.unique(m_vals, return_inverse=True)
    m_idx = m_idx.astype(np.int64)
    m_full = _full_period_bars(df_d, m_idx)
    m_full_high = m_full["high"].to_numpy(dtype=float)
    m_full_low = m_full["low"].to_numpy(dtype=float)
    m_full_close = m_full["close"].to_numpy(dtype=float)

    mg = df_d.groupby(m_idx, sort=False)
    m_ph = mg["high"].cummax().to_numpy(dtype=float)
    m_pl = mg["low"].cummin().to_numpy(dtype=float)

    rmax11 = pd.Series(m_full_high).rolling(11, min_periods=1).max().to_numpy(dtype=float)
    rmin11 = pd.Series(m_full_low).rolling(11, min_periods=1).min().to_numpy(dtype=float)
    kp_m = np.maximum(m_idx - 1, 0)
    h12 = np.where(m_idx >= 1, np.maximum(rmax11[kp_m], m_ph), m_ph)
    l12 = np.where(m_idx >= 1, np.minimum(rmin11[kp_m], m_pl), m_pl)
    pos12 = np.where(h12 > l12, (close - l12) / (h12 - l12), np.nan)
    pos_arr = pos12

    has3m = m_idx >= 2
    c1 = np.full(n, np.nan, dtype=float)
    c2 = np.full(n, np.nan, dtype=float)
    if has3m.any():
        c1[has3m] = m_full_close[kp_m[has3m]]
        c2[has3m] = m_full_close[np.maximum(kp_m[has3m] - 1, 0)]
    c_hi = np.maximum(np.maximum(close, c1), c2)
    c_lo = np.minimum(np.minimum(close, c1), c2)
    amp = np.where(c_lo > 0, (c_hi - c_lo) / c_lo, np.nan)
    amp_arr = amp

    t1_low = np.full(n, np.nan, dtype=float)
    t2_low = np.full(n, np.nan, dtype=float)
    if has3m.any():
        t1_low[has3m] = m_full_low[kp_m[has3m]]
        t2_low[has3m] = m_full_low[np.maximum(kp_m[has3m] - 1, 0)]
    if mode == "month_over_month":
        # 方案A：本月低点（截至当日累计最低）不破上月低点
        m_low_ok = m_pl >= t1_low
    elif mode == "legacy":
        m_low_ok = np.minimum(m_pl, t1_low) >= t2_low
    else:
        raise ValueError(f"unknown monthly_low_mode: {mode}")

    # ---------- 周线 ----------
    w_vals = dt.to_period("W-FRI").astype(np.int64).to_numpy()
    _, w_idx = np.unique(w_vals, return_inverse=True)
    w_idx = w_idx.astype(np.int64)
    w_full = _full_period_bars(df_d, w_idx)
    w_full_low = w_full["low"].to_numpy(dtype=float)

    wg = df_d.groupby(w_idx, sort=False)
    w_pl = wg["low"].cummin().to_numpy(dtype=float)

    rmin4w = pd.Series(w_full_low).rolling(4, min_periods=1).min().to_numpy(dtype=float)
    kp_w = np.maximum(w_idx - 1, 0)
    prev4 = rmin4w[np.maximum(w_idx - 2, 0)]
    last2 = np.minimum(w_pl, w_full_low[kp_w])
    w_ok = last2 >= prev4

    ok = (
        (m_idx >= 5)
        & (w_idx >= 7)
        & (pos12 <= 0.40)
        & (amp <= 0.30)
        & m_low_ok
        & w_ok
    )
    return {"ok": ok, "pos": pos_arr, "amp": amp_arr}


# ==================== 大周期条件 ====================

def check_monthly_and_weekly(df_w, df_m):
    """
    模型一/模型二大周期底部确认条件：
    月线分位<=40% + 近3月振幅<=30% + 月线近2月不破前第3月低 + 周线近2周不破前4周低
    返回 (is_passed, info_str)
    """
    if len(df_m) < 6 or len(df_w) < 8:
        return False, ""

    lookback_m = df_m.iloc[-12:] if len(df_m) >= 12 else df_m
    m_high, m_low = lookback_m["high"].max(), lookback_m["low"].min()
    if m_high == m_low:
        return False, ""
    pos_ratio = (df_m.iloc[-1]["close"] - m_low) / (m_high - m_low)
    if pos_ratio > 0.40:
        return False, ""

    m_t0, m_t1, m_t2 = df_m.iloc[-1], df_m.iloc[-2], df_m.iloc[-3]
    recent_3m_closes = df_m.iloc[-3:]["close"]
    m_amp = (recent_3m_closes.max() - recent_3m_closes.min()) / recent_3m_closes.min()
    if m_amp > 0.30 or min(m_t0["low"], m_t1["low"]) < m_t2["low"]:
        return False, ""

    if df_w.iloc[-2:]["low"].min() < df_w.iloc[-6:-2]["low"].min():
        return False, ""

    return True, f"月线分位:{pos_ratio:.1%}, 近3月振幅:{m_amp:.1%}"


def check_model2_htf(df_w, df_m, config=None):
    """
    模型二专用大周期条件（与模型一共享的 check_monthly_and_weekly 隔离）：
    - 月线分位 <= 40%、近3月收盘振幅 <= 30%；
    - 月线低点默认方案A：本月低点 >= 上月低点（本月不再创新低）；
    - 周线近2周低点不破前4周低点。
    返回 (is_passed, info_str)
    """
    cfg = {**MODEL2_HTF_CONFIG, **(config or {})}
    mode = cfg["monthly_low_mode"]
    if len(df_m) < 6 or len(df_w) < 8:
        return False, ""

    lookback_m = df_m.iloc[-12:] if len(df_m) >= 12 else df_m
    m_high, m_low = lookback_m["high"].max(), lookback_m["low"].min()
    if m_high == m_low:
        return False, ""
    pos_ratio = (df_m.iloc[-1]["close"] - m_low) / (m_high - m_low)
    if pos_ratio > 0.40:
        return False, ""

    m_t0, m_t1, m_t2 = df_m.iloc[-1], df_m.iloc[-2], df_m.iloc[-3]
    recent_3m_closes = df_m.iloc[-3:]["close"]
    m_amp = (recent_3m_closes.max() - recent_3m_closes.min()) / recent_3m_closes.min()
    if m_amp > 0.30:
        return False, ""
    if mode == "month_over_month":
        if m_t0["low"] < m_t1["low"]:
            return False, ""
    elif mode == "legacy":
        if min(m_t0["low"], m_t1["low"]) < m_t2["low"]:
            return False, ""
    else:
        raise ValueError(f"unknown monthly_low_mode: {mode}")

    if df_w.iloc[-2:]["low"].min() < df_w.iloc[-6:-2]["low"].min():
        return False, ""

    return True, f"月线分位:{pos_ratio:.1%}, 近3月振幅:{m_amp:.1%}"


def check_model3_htf(df_w, df_m):
    """
    模型三专用大周期条件：
    仅保留月线近12个月高低点分位 <= 40%，去掉周线近2周不破前4周低点及月线振幅/止跌限制。
    返回 (is_passed, info_str)
    """
    if df_m is None or len(df_m) < 1:
        return False, ""

    lookback_m = df_m.iloc[-12:] if len(df_m) >= 12 else df_m
    m_high, m_low = lookback_m["high"].max(), lookback_m["low"].min()
    if m_high == m_low:
        return False, ""

    pos_ratio = (df_m.iloc[-1]["close"] - m_low) / (m_high - m_low)
    if pos_ratio > 0.40:
        return False, ""

    return True, f"月线分位:{pos_ratio:.1%}"


# ==================== 四大买点模型 ====================

def model_single_yang(df, df_w, df_m, t0, t1, t2, recent_low):
    """
    模型一：单阳点火_次日缩量低吸（TCL/小商品城型）
    趋势启动初段 + 大周期共振
    """
    htf_ok, htf_info = check_monthly_and_weekly(df_w, df_m)
    vol_ma5_t1 = df.iloc[-7:-2]["amount"].mean()
    cond = (
        htf_ok
        and (t0["close"] >= t0["MA5"] * 0.995)
        and (t0["MA5"] > t0["MA20"])
        and (t0["MACD"] > 0 and t0["DIF"] < 0.15 and t0["DIF"] > t1["DIF"])
        and (-3.2 <= t0["pct_chg"] <= 1.5)
        and (t1["pct_chg"] >= 2.2)
        and (t1["amount"] >= vol_ma5_t1 * 1.45)
        and (t0["amount"] < t1["amount"] * 0.95)
        and (t0["close"] >= (t1["open"] + t1["close"]) / 2)
        and (t0["low"] > recent_low)
    )
    if cond:
        return "单阳点火_次日缩量低吸(TCL/小商品城型)", htf_info
    return None, ""


def model_double_volume(df, df_w, df_m, t0, t1, t2, recent_low):
    """
    模型二：倍量大阳_两日缩量回踩（森麒麟型）
    强势突破洗盘 + 大周期共振 + 量价健康度约束
    """
    if len(df) < 23:
        return None, ""
    htf_ok, htf_info = check_model2_htf(df_w, df_m)
    cfg = MODEL2_DAILY_CONFIG
    vol_ma5_t2 = df.iloc[-8:-3]["amount"].mean()
    vol_ma20_t2 = df.iloc[-23:-3]["amount"].mean()
    pre5 = df.iloc[-8:-3]
    pre5_low = pre5["low"].min()
    pre5_range = (pre5["high"].max() - pre5_low) / pre5_low if pre5_low > 0 else np.inf
    t0_amp = (t0["high"] - t0["low"]) / t0["close"]
    cond = (
        htf_ok
        and (t0["close"] >= t0["MA5"] * 0.995)
        and (t0["MA5"] > t0["MA20"])
        and (t0["MACD"] > 0 and t0["DIF"] < 0.15 and t0["DIF"] > t1["DIF"])
        and (-3.2 <= t0["pct_chg"] <= 1.5)
        and (t2["pct_chg"] >= 4.0)
        and (t2["amount"] >= vol_ma5_t2 * 1.7)
        and (t2["amount"] <= vol_ma20_t2 * cfg["t2_vol20_max"])
        and (-3.0 <= t1["pct_chg"] <= 0.5)
        and (t1["amount"] < t2["amount"] * 0.70)
        and (-3.0 <= t0["pct_chg"] <= 0.5)
        and (t0["amount"] < t1["amount"] * 0.95)
        and (t0["amount"] <= vol_ma5_t2 * cfg["t0_vol_ma5_max"])
        and (t0["close"] >= (t2["open"] + t2["close"]) / 2)
        and (t0["low"] > recent_low)
        and (pre5_range <= cfg["pre5_range_max"])
        and (t0_amp <= cfg["t0_amp_max"])
    )
    if cond:
        return "倍量大阳_两日缩量回踩(森麒麟型)", htf_info
    return None, ""


MODEL2_PATTERN_NAME = "倍量大阳_两日缩量回踩(森麒麟型)"


def model2_htf_info(pos, amp):
    return f"月线分位:{pos:.1%}, 近3月振幅:{amp:.1%}"


def _model2_daily_conditions(df):
    """模型二除大周期外的日线条件（df 已截取最近<=90根日线）。"""
    n = len(df)
    if n < 23:
        return False
    cfg = MODEL2_DAILY_CONFIG

    close = df["close"].to_numpy(dtype=float)
    open_ = df["open"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    amount = df["amount"].to_numpy(dtype=float)
    pct = df["pct_chg"].to_numpy(dtype=float)
    ma5 = df["MA5"].to_numpy(dtype=float)
    ma20 = df["MA20"].to_numpy(dtype=float)
    macd = df["MACD"].to_numpy(dtype=float)
    dif = df["DIF"].to_numpy(dtype=float)

    t0_close, t0_ma5, t0_ma20 = close[-1], ma5[-1], ma20[-1]
    t0_macd, t0_dif = macd[-1], dif[-1]
    t1_dif = dif[-2]
    t0_pct = pct[-1]
    t2_pct = pct[-3]
    t1_pct = pct[-2]
    t2_amt = amount[-3]
    t1_amt = amount[-2]
    t0_amt = amount[-1]
    t0_low = low[-1]
    t0_high = high[-1]
    t2_open = open_[-3]
    t2_close = close[-3]
    recent_low = low[-20:-2].min()
    vol_ma5_t2 = amount[-8:-3].mean()
    vol_ma20_t2 = amount[-23:-3].mean()
    pre5_low = low[-8:-3].min()
    pre5_range = (high[-8:-3].max() - pre5_low) / pre5_low if pre5_low > 0 else np.inf
    t0_amp = (t0_high - t0_low) / t0_close

    return (
        (t0_close >= t0_ma5 * 0.995)
        and (t0_ma5 > t0_ma20)
        and (t0_macd > 0 and t0_dif < 0.15 and t0_dif > t1_dif)
        and (-3.2 <= t0_pct <= 1.5)
        and (t2_pct >= 4.0)
        and (t2_amt >= vol_ma5_t2 * 1.7)
        and (t2_amt <= vol_ma20_t2 * cfg["t2_vol20_max"])
        and (-3.0 <= t1_pct <= 0.5)
        and (t1_amt < t2_amt * 0.70)
        and (-3.0 <= t0_pct <= 0.5)
        and (t0_amt < t1_amt * 0.95)
        and (t0_amt <= vol_ma5_t2 * cfg["t0_vol_ma5_max"])
        and (t0_close >= (t2_open + t2_close) / 2)
        and (t0_low > recent_low)
        and (pre5_range <= cfg["pre5_range_max"])
        and (t0_amp <= cfg["t0_amp_max"])
    )


def check_model2_daily_signal(df_90):
    """只检查模型二的日线条件（大周期由调用方通过预计算结果判断）。"""
    return _model2_daily_conditions(df_90)


def model_oversold_ma5(df, df_w, df_m, t0, t1, t2, recent_low):
    """
    模型三：超跌底部_放量首站MA5（云图控股型）
    月线分位<=40% + 日线超跌首站MA5
    """
    htf_ok, htf_info = check_model3_htf(df_w, df_m)
    vol_ma5_t0 = df.iloc[-6:-1]["amount"].mean()
    cond = (
        htf_ok
        and (t0["MA5"] < t0["MA20"])
        and (t0["close"] <= t0["MA20"] * 0.96)
        and (t1["close"] <= t1["MA5"])
        and (t0["close"] > t0["MA5"])
        and (1.5 <= t0["pct_chg"] <= 5.0)
        and (t1["pct_chg"] > -1.0)
        and (t0["amount"] > t1["amount"] > t2["amount"])
        and (t0["amount"] >= vol_ma5_t0 * 1.2)
        and (t0["DIF"] < -0.10)
        and (t0["DIF"] > t1["DIF"])
        and (t0["MACD"] > t1["MACD"] > t2["MACD"])
        and (t0["K"] < 35)
        and (t0["J"] > t0["K"] > t0["D"])
        and (t1["J"] <= t1["D"] + 2.0)
    )
    if cond:
        return "超跌底部_放量首站MA5(云图控股型)", htf_info
    return None, ""


MODEL4_PATTERN_NAME = "上升趋势回调_单针探底_均线收敛_放量启动(仙鹤股份型)"


def _model4_daily_conditions(df):
    """模型四除大周期外的日线条件（df 已截取最近<=90根日线）。使用 numpy 避免 pandas 逐行开销。"""
    n = len(df)
    if n < 25:
        return False

    close = df["close"].to_numpy(dtype=float)
    open_ = df["open"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    amount = df["amount"].to_numpy(dtype=float)
    pct = df["pct_chg"].to_numpy(dtype=float)
    ma5 = df["MA5"].to_numpy(dtype=float)
    ma10 = df["MA10"].to_numpy(dtype=float)
    ma20 = df["MA20"].to_numpy(dtype=float)
    ma180 = df["MA180"].to_numpy(dtype=float) if "MA180" in df.columns else np.full(n, np.nan)

    t0_close, t0_low, t0_pct = close[-1], low[-1], pct[-1]
    t0_ma5, t0_ma10, t0_ma20 = ma5[-1], ma10[-1], ma20[-1]

    # 2. 中长周期回调：近90日高点回撤 8%-25%
    lb_start = max(0, n - 90)
    lb_end = n - 1  # 不含 t0
    if lb_end <= lb_start:
        return False
    seg_high = high[lb_start:lb_end]
    high_pos = lb_start + int(np.argmax(seg_high))
    recent_high = float(high[high_pos])
    if recent_high <= 0:
        return False
    drawdown = (recent_high - t0_close) / recent_high
    if not (0.08 <= drawdown <= 0.25):
        return False

    # 2.5 单针探底：在本轮回调区间（90日高点之后到 t-1）找最近一根有效探针
    pb_low = low[high_pos:lb_end]
    seg_low = float(pb_low.min())
    cand_off = np.where(pb_low <= seg_low * 1.02)[0]
    valid_pos = None
    for off in cand_off[::-1]:  # 从最近往回找
        i = high_pos + int(off)
        o, c, l = open_[i], close[i], low[i]
        lower_shadow = min(o, c) - l
        body = abs(c - o)
        if c > o and body > 0 and lower_shadow >= body * 1.5:
            valid_pos = i
            break
    if valid_pos is None:
        return False
    ma180_val = ma180[valid_pos]
    if pd.notna(ma180_val):
        ratio = low[valid_pos] / ma180_val
        if not (0.90 <= ratio <= 1.10):
            return False

    # 3. 均线收敛：MA5/10/20三线粘合
    if ma10[-1] == 0 or ma20[-1] == 0:
        return False
    ma_spread_1 = abs(t0_ma5 - t0_ma10) / t0_ma10
    ma_spread_2 = abs(t0_ma10 - t0_ma20) / t0_ma20
    if ma_spread_1 > 0.02 or ma_spread_2 > 0.02:
        return False
    if n < 6 or t0_ma20 < ma20[-6] * 0.99:
        return False

    # 4. 寻找点火阳线（t-3 或 t-4）
    ignition_idx = None
    for offset in (3, 4):
        i = n - offset
        if i < 5:
            continue
        vol_ma5_before = float(amount[i - 5:i].mean())
        if (pct[i] >= 2.0 and amount[i] >= vol_ma5_before * 1.3
                and close[i] > ma5[i]):
            ignition_idx = i
            break
    if ignition_idx is None:
        return False

    # 5. 点火后缩量回调（点火日之后到t0）
    post_len = n - (ignition_idx + 1)
    if post_len < 2 or post_len > 4:
        return False
    if np.any(amount[ignition_idx + 1:] >= amount[ignition_idx] * 0.85):
        return False

    # 6. t0 企稳确认
    if not (-1.5 <= t0_pct <= 1.0):
        return False
    if t0_close < open_[ignition_idx]:
        return False
    if t0_low <= low[ignition_idx - 1]:
        return False
    if t0_close < t0_ma5 * 0.995:
        return False
    return True


def model_uptrend_pullback(df, df_w, df_m, t0, t1, t2, recent_low):
    """
    模型四：上升趋势回调_单针探底_均线收敛_放量启动（仙鹤股份型）
    月线多头结构 + 月线动能 + 周线中长期趋势 + 周线回调确认 + 中长周期回调 + 单针探底
    + 均线收敛 + 放量阳线点火 + 缩量回调末端买点
    """
    # 1. 大周期：月线多头结构/动能 + 周线中长期趋势/回调确认
    htf_ok, htf_info = check_model4_htf(df_w, df_m)
    if not htf_ok:
        return None, ""
    if not _model4_daily_conditions(df):
        return None, ""
    return MODEL4_PATTERN_NAME, htf_info


def check_model4_daily_signal(df_90):
    """只检查模型四的日线条件（大周期由调用方通过预计算结果判断）。
    df_90 为截至信号日的最近 <=90 根日线。"""
    return _model4_daily_conditions(df_90)


# ==================== 模型注册表 ====================

# 新增/删除/重排模型只需修改这个列表即可
PATTERN_MODELS = [
    model_single_yang,    # 模型一
    model_double_volume,  # 模型二
    model_oversold_ma5,   # 模型三
    model_uptrend_pullback,  # 模型四
]


# ==================== 统一入口 ====================

def check_core_buy_signal(df_d, df_w, df_m, models=None):
    """
    核心买点模型总入口（四大实战模型并联，各自在模型内部包含大周期月/周线条件）。
    可选 models 参数只跑指定子集（如 models=[model_uptrend_pullback]）。
    返回 (pattern_name, htf_info)；未命中返回 (None, "")。
    """
    df = df_d.iloc[-90:].reset_index(drop=True)
    if len(df) < 25:
        return None, ""

    t0 = df.iloc[-1]  # 今天（买点日）
    t1 = df.iloc[-2]  # 昨天
    t2 = df.iloc[-3]  # 前天
    recent_low = df.iloc[-20:-2]["low"].min()

    model_list = PATTERN_MODELS if models is None else models
    for model_fn in model_list:
        pattern_name, htf_info = model_fn(df, df_w, df_m, t0, t1, t2, recent_low)
        if pattern_name:
            return pattern_name, htf_info

    return None, ""