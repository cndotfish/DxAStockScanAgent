"""
选股模式模块
=============
所有与"买点模型"相关的条件判断都集中在这里，
修改选股策略时只需改这个文件，不影响主流程代码。
"""
import pandas as pd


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
    强势突破洗盘 + 大周期共振
    """
    htf_ok, htf_info = check_monthly_and_weekly(df_w, df_m)
    vol_ma5_t2 = df.iloc[-8:-3]["amount"].mean()
    cond = (
        htf_ok
        and (t0["close"] >= t0["MA5"] * 0.995)
        and (t0["MA5"] > t0["MA20"])
        and (t0["MACD"] > 0 and t0["DIF"] < 0.15 and t0["DIF"] > t1["DIF"])
        and (-3.2 <= t0["pct_chg"] <= 1.5)
        and (t2["pct_chg"] >= 4.0)
        and (t2["amount"] >= vol_ma5_t2 * 1.7)
        and (-3.0 <= t1["pct_chg"] <= 0.5)
        and (t1["amount"] < t2["amount"] * 0.70)
        and (-3.0 <= t0["pct_chg"] <= 0.5)
        and (t0["amount"] < t1["amount"] * 0.95)
        and (t0["close"] >= (t2["open"] + t2["close"]) / 2)
        and (t0["low"] > recent_low)
    )
    if cond:
        return "倍量大阳_两日缩量回踩(森麒麟型)", htf_info
    return None, ""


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


def model_uptrend_pullback(df, df_w, df_m, t0, t1, t2, recent_low):
    """
    模型四：上升趋势回调_单针探底_均线收敛_放量启动（仙鹤股份型）
    大周期上升趋势 + 中长周期回调 + 单针探底 + 均线收敛 + 放量阳线点火 + 缩量回调末端买点
    """
    # 1. 大周期：上升趋势（月线收盘高于12个月前）
    if len(df_m) < 12:
        return None, ""
    m_now = df_m.iloc[-1]["close"]
    m_12ago = df_m.iloc[-12]["close"]
    if m_now <= m_12ago * 1.02:
        return None, ""
    htf_info = f"月线上升:{((m_now/m_12ago)-1):.1%}"

    # 2. 中长周期回调：近90日高点回撤 8%-25%
    lookback = df.iloc[-90:-1] if len(df) >= 90 else df.iloc[:-1]
    recent_high = lookback["high"].max()
    drawdown = (recent_high - t0["close"]) / recent_high
    if not (0.08 <= drawdown <= 0.25):
        return None, ""

    # 2.5 单针探底：在本轮回调区间（90日高点之后）找，而不是整个90日窗口
    high_pos = lookback["high"].idxmax()
    pullback_seg = lookback.loc[high_pos:] if high_pos in lookback.index else lookback
    seg_low = pullback_seg["low"].min()
    candidates = pullback_seg[pullback_seg["low"] <= seg_low * 1.02].copy()
    
    
    candidates["lower_shadow"] = candidates.apply(
        lambda r: min(r["open"], r["close"]) - r["low"], axis=1
    )
    candidates["body"] = candidates.apply(
        lambda r: abs(r["close"] - r["open"]), axis=1
    )
    candidates["is_yang"] = candidates["close"] > candidates["open"]
    candidates["valid"] = (
        candidates["is_yang"]
        & (candidates["body"] > 0)
        & (candidates["lower_shadow"] >= candidates["body"] * 1.5)
    )
    valid_probes = candidates[candidates["valid"]].sort_values("date", ascending=False)
    if valid_probes.empty:
        return None, ""
    probe = valid_probes.iloc[0]

    # 2.6 距 MA180 10% 以内（区间判断：探底低点在 MA180 的 -10% ~ +10%）
    ma180_at_probe = probe.get("MA180", None)
    if ma180_at_probe is not None and pd.notna(ma180_at_probe):
        ratio = probe["low"] / ma180_at_probe
        if not (0.90 <= ratio <= 1.10):
            return None, ""

    # 3. 均线收敛：MA5/10/20三线粘合
    ma_spread_1 = abs(t0["MA5"] - t0["MA10"]) / t0["MA10"]
    ma_spread_2 = abs(t0["MA10"] - t0["MA20"]) / t0["MA20"]
    if ma_spread_1 > 0.02 or ma_spread_2 > 0.02:
        return None, ""
    ma20_5ago = df.iloc[-6]["MA20"]
    if t0["MA20"] < ma20_5ago * 0.99:
        return None, ""

    # 4. 寻找点火阳线（t-3 或 t-4）
    ignition = None
    ignition_idx = None
    for offset in [3, 4]:
        cand = df.iloc[-offset]
        vol_ma5_before = df.iloc[-offset-5:-offset]["amount"].mean()
        if (cand["pct_chg"] >= 2.0 and
            cand["amount"] >= vol_ma5_before * 1.3 and
            cand["close"] > cand["MA5"]):
            ignition = cand
            ignition_idx = len(df) - offset
            break
    if ignition is None:
        return None, ""

    # 5. 点火后缩量回调（点火日之后到t0）
    post_ignition = df.iloc[ignition_idx+1:]
    if len(post_ignition) < 2 or len(post_ignition) > 4:
        return None, ""
    for _, day in post_ignition.iterrows():
        if day["amount"] >= ignition["amount"] * 0.85:
            return None, ""

    # 6. t0 企稳确认
    if not (-1.5 <= t0["pct_chg"] <= 1.0):
        return None, ""
    if t0["close"] < ignition["open"]:
        return None, ""
    if t0["low"] <= df.iloc[ignition_idx-1]["low"]:
        return None, ""
    if t0["close"] < t0["MA5"] * 0.995:
        return None, ""

    return "上升趋势回调_单针探底_均线收敛_放量启动(仙鹤股份型)", htf_info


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