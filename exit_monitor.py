# -*- coding: utf-8 -*-
"""持仓卖出规则检查（实盘 14:30 扫描与交易明细状态展示共用）。"""
import numpy as np
import pandas as pd


def _find_entry_idx(df, entry_date):
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
    target = str(entry_date)[:10]
    idx = -1
    for i, d in enumerate(dates):
        if d <= target:
            idx = i
        else:
            break
    return idx


def evaluate_model2_dual(df, entry_date, entry_price, cfg):
    """模型二双模式出场重放。

    df: 已计算指标的日线 DataFrame（含 date/open/high/low/close/MA5，最后一行可为盘中临时K线）
    规则与 backtest_engine.evaluate_entry_model2(exit_mode='dual') 一致：
    初始 -sl% 收盘止损；3天无浮盈；基础最长 base_max_hold 天；
    首次盘中触及 +tp%：若收盘 >= MA5 且收盘浮盈 >= trend_close_gain_pct%，进入趋势模式；
    否则按 +tp% 止盈；趋势模式收盘跌破 MA5 卖出，最长 trend_max_hold 天。
    """
    result = {
        "exit_mode": "dual",
        "triggered": False,
        "reason": None,
        "trigger_date": None,
        "trigger_price": None,
        "state": {"ever_profit": False, "tp_touched": False, "trend_mode": False, "max_profit": 0.0},
    }
    if df is None or len(df) < 2:
        return result
    idx = _find_entry_idx(df, entry_date)
    if idx < 0 or idx >= len(df) - 1:
        return result
    entry_price = float(entry_price)
    if entry_price <= 0:
        return result
    tp_pct = float(cfg.get("tp_pct", 7.0))
    sl_pct = float(cfg.get("sl_pct", 3.0))
    obs_days = int(cfg.get("obs_days", 3))
    base_max_hold = int(cfg.get("base_max_hold", 20))
    trend_close_gain = float(cfg.get("trend_close_gain_pct", 4.0))
    trend_max_hold = int(cfg.get("trend_max_hold", 40))

    highs = df["high"].to_numpy(dtype=float)
    opens = df["open"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    ma5 = df["MA5"].to_numpy(dtype=float)
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()

    sl_price = entry_price * (1 - sl_pct / 100.0)
    tp_price = entry_price * (1 + tp_pct / 100.0)
    ever_profit = False
    tp_touched = False
    holding = False
    max_profit = 0.0

    def trigger(p, reason, price):
        return {
            "exit_mode": "dual",
            "triggered": True,
            "reason": reason,
            "trigger_date": dates[p],
            "trigger_price": round(float(price), 4),
            "state": {
                "ever_profit": ever_profit,
                "tp_touched": tp_touched,
                "trend_mode": holding,
                "max_profit": round(max_profit, 4),
            },
        }

    end = min(idx + trend_max_hold, len(df) - 1)
    for p in range(idx + 1, end + 1):
        hi, op, cl = highs[p], opens[p], closes[p]
        profit_p = hi / entry_price - 1.0
        if profit_p > max_profit:
            max_profit = profit_p
        if hi > entry_price:
            ever_profit = True
        if not holding:
            if cl <= sl_price:
                return trigger(p, "止损", cl)
            if hi >= tp_price:
                tp_touched = True
                strong = (
                    (not np.isnan(ma5[p]))
                    and cl >= ma5[p]
                    and (cl / entry_price - 1.0) * 100.0 >= trend_close_gain
                )
                if strong:
                    holding = True
                    continue
                return trigger(p, f"止盈+{tp_pct:g}%", max(op, tp_price))
            if (p - idx) >= obs_days and not ever_profit:
                return trigger(p, "时间(3天无浮盈)", cl)
            if (p - idx) >= base_max_hold:
                return trigger(p, f"时间({base_max_hold}天上限)", cl)
        else:
            if (not np.isnan(ma5[p])) and cl < ma5[p]:
                return trigger(p, "趋势模式破MA5", cl)
            if (p - idx) >= trend_max_hold:
                return trigger(p, f"趋势模式时间{trend_max_hold}天", cl)

    result.update({
        "state": {
            "ever_profit": ever_profit,
            "tp_touched": tp_touched,
            "trend_mode": holding,
            "max_profit": round(max_profit, 4),
        }
    })
    return result


def evaluate_model4_fixed(df, entry_date, entry_price, cfg):
    """模型四固定三段出场：TP +tp% / SL -sl% / 最长 max_hold 交易日。"""
    result = {
        "exit_mode": "fixed",
        "triggered": False,
        "reason": None,
        "trigger_date": None,
        "trigger_price": None,
        "state": {"max_profit": 0.0},
    }
    if df is None or len(df) < 2:
        return result
    idx = _find_entry_idx(df, entry_date)
    if idx < 0 or idx >= len(df) - 1:
        return result
    entry_price = float(entry_price)
    if entry_price <= 0:
        return result
    tp_pct = float(cfg.get("tp_pct", 20.0))
    sl_pct = float(cfg.get("sl_pct", 11.0))
    max_hold = int(cfg.get("max_hold", 20))
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
    sl_price = entry_price * (1 - sl_pct / 100.0)
    tp_price = entry_price * (1 + tp_pct / 100.0)
    max_profit = 0.0
    end = min(idx + max_hold, len(df) - 1)
    for p in range(idx + 1, end + 1):
        hi, lo, cl = highs[p], lows[p], closes[p]
        max_profit = max(max_profit, hi / entry_price - 1.0)
        # 止损优先（保守）
        if lo <= sl_price:
            result.update({
                "triggered": True,
                "reason": f"止损-{sl_pct:g}%",
                "trigger_date": dates[p],
                "trigger_price": round(float(min(cl, sl_price)), 4),
                "state": {"max_profit": round(max_profit, 4)},
            })
            return result
        if hi >= tp_price:
            result.update({
                "triggered": True,
                "reason": f"止盈+{tp_pct:g}%",
                "trigger_date": dates[p],
                "trigger_price": round(float(max(cl, tp_price)), 4),
                "state": {"max_profit": round(max_profit, 4)},
            })
            return result
        if (p - idx) >= max_hold:
            result.update({
                "triggered": True,
                "reason": f"时间({max_hold}天上限)",
                "trigger_date": dates[p],
                "trigger_price": round(float(cl), 4),
                "state": {"max_profit": round(max_profit, 4)},
            })
            return result
    result["state"] = {"max_profit": round(max_profit, 4)}
    return result


def evaluate_holding(position, df, strategy):
    """根据持仓对应策略的出场模式检查卖出信号。"""
    exit_mode = (strategy or {}).get("exit_mode") or "manual"
    cfg = (strategy or {}).get("config") or {}
    if exit_mode == "manual":
        return {
            "exit_mode": "manual",
            "triggered": False,
            "reason": None,
            "trigger_date": None,
            "trigger_price": None,
            "state": {"exit_mode": "manual"},
        }
    entry_date = str(position.get("buy_time", ""))[:10]
    entry_price = position.get("buy_price")
    if exit_mode == "dual":
        return evaluate_model2_dual(df, entry_date, entry_price, cfg)
    if exit_mode == "fixed":
        return evaluate_model4_fixed(df, entry_date, entry_price, cfg)
    return {
        "exit_mode": exit_mode,
        "triggered": False,
        "reason": None,
        "trigger_date": None,
        "trigger_price": None,
        "state": {"exit_mode": exit_mode},
    }
