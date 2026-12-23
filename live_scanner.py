# -*- coding: utf-8 -*-
"""实盘扫描服务：14:30 买入信号扫描 + 持仓卖出规则检查。

复用 a_stock_scanner 的缓存/实时快照/指标计算，以及 stock_patterns 的四个选股模型。
"""
import os
import time
import traceback
from datetime import datetime

import numpy as np
import pandas as pd

import a_stock_scanner as scanner
import exit_monitor
import portfolio_store as store
import stock_patterns as sp

MODEL_FUNCS = {
    "model_single_yang": sp.model_single_yang,
    "model_double_volume": sp.model_double_volume,
    "model_oversold_ma5": sp.model_oversold_ma5,
    "model_uptrend_pullback": sp.model_uptrend_pullback,
}

_MODEL_FUNC_BY_KEY = dict(MODEL_FUNCS)
_REGIME_CACHE = {}


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _safe_float(x, default=np.nan):
    try:
        v = float(x)
        return v
    except Exception:
        return default


def _load_name_map():
    """获取代码->名称映射；失败则回退到本地缓存代码列表。"""
    try:
        pool = scanner.get_base_stock_pool()
        return {str(r["代码"]).zfill(6): str(r["名称"]) for _, r in pool.iterrows()}, pool
    except Exception:
        symbols = [s for s in os.listdir(scanner.CACHE_DIR) if s.endswith(".pkl")] if os.path.isdir(scanner.CACHE_DIR) else []
        codes = sorted(s[:-4] for s in symbols)
        pool = pd.DataFrame({"代码": codes, "名称": [""] * len(codes)})
        return {c: "" for c in codes}, pool


def _compute_market_regime_for_symbols(symbols, target_date, is_intraday, spot_map, mf_ma=60):
    """用本地缓存 + 当日实时快照计算等权指数、MA 和市场宽度。

    返回 dict(allow, close, ma, breadth, target_date)。
    """
    cache_dir = scanner.CACHE_DIR
    target_ts = pd.Timestamp(str(target_date))
    # 1) 读取每只股票最近 ~mf_ma+30 根日线，合成截至 target_date 的 pct_chg / MA20
    records = []
    all_dates = set()
    for sym in symbols:
        path = os.path.join(cache_dir, f"{sym}.pkl")
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_pickle(path)
        except Exception:
            continue
        if df is None or df.empty or "date" not in df.columns:
            continue
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        closes = df["close"].astype(float).tolist()
        dates = df["date"].dt.strftime("%Y-%m-%d").tolist()
        # 只保留最后 mf_ma+35 根
        keep = mf_ma + 35
        closes = closes[-keep:]
        dates = dates[-keep:]
        # 盘中/盘后：若快照日期晚于缓存最后日期，则追加当日临时收盘
        if is_intraday and sym in spot_map:
            spot = spot_map[sym]
            px = float(spot.get("close", 0) or 0)
            if px > 0 and (not dates or dates[-1] < str(target_date)):
                closes.append(px)
                dates.append(str(target_date))
        if not closes:
            continue
        pct_chgs = [0.0] + [(closes[i] / closes[i - 1] - 1.0) * 100.0 for i in range(1, len(closes))]
        ma20_list = []
        for i in range(len(closes)):
            if i >= 19:
                ma20_list.append(float(np.mean(closes[i - 19:i + 1])))
            else:
                ma20_list.append(np.nan)
        records.append((dates, closes, pct_chgs, ma20_list))
        all_dates.update(dates)

    if not records:
        return {"allow": False, "close": np.nan, "ma": np.nan, "breadth": 0.0, "target_date": str(target_date)}

    calendar = sorted(d for d in all_dates if d <= str(target_date))
    if not calendar:
        return {"allow": False, "close": np.nan, "ma": np.nan, "breadth": 0.0, "target_date": str(target_date)}
    # 只需最后 mf_ma+10 天
    calendar = calendar[-(mf_ma + 10):]
    date_pos = {d: i for i, d in enumerate(calendar)}
    n = len(calendar)
    sum_pct = np.zeros(n)
    cnt_pct = np.zeros(n)
    sum_above = np.zeros(n)
    cnt_breadth = np.zeros(n)
    for dates, closes, pct_list, ma20_list in records:
        # 向后兼容：盘中分支中 pct/ma20 是标量
        for j, d in enumerate(dates):
            k = date_pos.get(d)
            if k is None:
                continue
            p = pct_list[j] if isinstance(pct_list, list) else pct_list
            m = ma20_list[j] if isinstance(ma20_list, list) else ma20_list
            c = closes[j]
            if p is not None and not pd.isna(p):
                sum_pct[k] += p
                cnt_pct[k] += 1
            if m is not None and not pd.isna(m):
                cnt_breadth[k] += 1
                if c > m:
                    sum_above[k] += 1
    avg_pct = np.where(cnt_pct > 0, sum_pct / np.maximum(cnt_pct, 1), 0.0)
    close_idx = 1000.0 * np.cumprod(1.0 + avg_pct / 100.0)
    ma = pd.Series(close_idx).rolling(mf_ma).mean().to_numpy()
    breadth = np.where(cnt_breadth > 0, sum_above / np.maximum(cnt_breadth, 1), 0.0)
    close_t = float(close_idx[-1])
    ma_t = float(ma[-1]) if not np.isnan(ma[-1]) else np.nan
    breadth_t = float(breadth[-1])
    return {
        "allow": bool((not np.isnan(ma_t)) and close_t > ma_t),
        "close": close_t,
        "ma": ma_t,
        "breadth": breadth_t,
        "target_date": str(target_date),
    }


def _get_market_regime_status(strategies, symbols, target_date, is_intraday, spot_map, progress_cb=None):
    """按启用的策略中涉及的市场过滤参数，计算各参数组合是否放行。"""
    needed = set()
    for st in strategies:
        cfg = st.get("config") or {}
        if cfg.get("market_filter"):
            needed.add((int(cfg.get("mf_ma", 60)), float(cfg.get("mf_breadth", 0.4))))
    out = {}
    for mf_ma, mf_breadth in needed:
        key = (str(target_date), bool(is_intraday), mf_ma, mf_breadth, len(symbols))
        if key in _REGIME_CACHE:
            out[(mf_ma, mf_breadth)] = _REGIME_CACHE[key]
            continue
        raw = _compute_market_regime_for_symbols(symbols, target_date, is_intraday, spot_map, mf_ma=mf_ma)
        raw["allow"] = bool(raw["allow"] and raw["breadth"] > mf_breadth)
        out[(mf_ma, mf_breadth)] = raw
        _REGIME_CACHE[key] = raw
    return out


def _model2_amp_ok(df_m, min_amp):
    if df_m is None or len(df_m) < 3:
        return False, np.nan
    c = df_m["close"].astype(float).iloc[-3:]
    lo, hi = float(c.min()), float(c.max())
    if lo <= 0:
        return False, np.nan
    amp = (hi - lo) / lo * 100.0
    return amp >= float(min_amp), amp


def _holding_days_from_df(df, buy_time):
    if df is None or df.empty:
        return 0
    buy_date = str(buy_time)[:10]
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return int(((dates > buy_date)).sum())


def _scan_buy_signals(pool, strategies, name_map, closed_end_date, target_date, is_intraday, spot_map,
                      regime_status, limit=None, progress_cb=None):
    """扫描全市场买入信号，命中后自动写入持仓。返回 (total, signals, bought, df_map)。"""
    rows = []
    for _, r in pool.iterrows():
        rows.append((str(r.get("代码", "")).zfill(6), str(r.get("名称", ""))))
    if limit:
        rows = rows[: int(limit)]
    total = len(rows)
    signals = 0
    bought = 0
    df_map = {}
    holding_symbols = {p["symbol"] for p in store.list_positions("holding")}
    scan_time = _now_str()
    for idx, (symbol, row_name) in enumerate(rows):
        name = name_map.get(symbol, row_name)
        try:
            if symbol in holding_symbols:
                continue
            spot_data = spot_map.get(symbol) if is_intraday else None
            if is_intraday and spot_data is None:
                continue
            df_d, df_w, df_m, _ = scanner.fetch_qfq_daily_with_cache(
                symbol=symbol,
                closed_end_date_str=closed_end_date,
                target_date_str=target_date,
                is_intraday=is_intraday,
                spot_data=spot_data,
                is_backtest=False,
            )
            if df_d is None:
                continue
            latest = df_d.iloc[-1]
            price = _safe_float(latest.get("close"))
            pct_chg = _safe_float(latest.get("pct_chg"), 0.0)
            hits = []
            for st in strategies:
                model_fn = _MODEL_FUNC_BY_KEY.get(st.get("model_key"))
                if model_fn is None:
                    continue
                cfg = st.get("config") or {}
                # 模型二附加过滤：amp10 + 市场环境
                extra = []
                if st.get("key") == "model2":
                    min_amp = float(cfg.get("min_amp", 0))
                    if min_amp > 0:
                        ok, amp = _model2_amp_ok(df_m, min_amp)
                        if not ok:
                            continue
                        extra.append(f"amp:{amp:.1f}%")
                    if cfg.get("market_filter"):
                        mf_ma = int(cfg.get("mf_ma", 60))
                        mf_breadth = float(cfg.get("mf_breadth", 0.4))
                        r = regime_status.get((mf_ma, mf_breadth))
                        if not r or not r.get("allow"):
                            continue
                        extra.append(
                            f"市场允许(等权指数{'≥' if r.get('allow') else '<'}MA{mf_ma},宽度{r.get('breadth',0):.0%})"
                        )
                pattern, info = scanner.check_core_buy_signal(df_d, df_w, df_m, models=[model_fn])
                if pattern:
                    reason = info or ""
                    if extra:
                        reason = (reason + " | " if reason else "") + " | ".join(extra)
                    hits.append((st, pattern, reason))
            if not hits:
                continue
            hits.sort(key=lambda x: x[0]["id"])
            # 第一命中策略自动买入；其余命中记为 ignored
            first_st, first_pattern, first_reason = hits[0]
            for i, (st, pattern, reason) in enumerate(hits):
                status = "bought" if i == 0 else "ignored"
                if i > 0:
                    reason = f"同一股票已由 {first_st['name']} 自动买入；{reason}"
                sid, created = store.record_signal(
                    trade_date=target_date, scan_time=scan_time, symbol=symbol, name=name,
                    strategy_id=st["id"], signal_price=price, pct_chg=pct_chg,
                    reason=reason, status=status,
                )
                if not created:
                    continue
                signals += 1
                store.add_event(
                    None, symbol, "signal_created", price=price, strategy_id=st["id"],
                    reason=reason, event_time=scan_time,
                    detail={"pattern": pattern, "trade_date": target_date, "status": status},
                )
                if i == 0:
                    pid = store.create_position_from_signal(
                        sid, target_date, scan_time, symbol, name, st["id"], price, reason=reason
                    )
                    holding_symbols.add(symbol)
                    bought += 1
        except Exception:
            # 单只失败不影响全市场扫描
            continue
        finally:
            if progress_cb and (idx % 50 == 0 or idx == total - 1):
                try:
                    progress_cb(idx + 1, total)
                except Exception:
                    pass
    return total, signals, bought, df_map


def _scan_sell_signals(holdings, closed_end_date, target_date, is_intraday, spot_map, progress_cb=None):
    """扫描持仓，更新当前价/浮盈/持有时间，并检查策略卖出规则。"""
    sell_signals = 0
    scan_time = _now_str()
    for j, pos in enumerate(holdings):
        symbol = pos["symbol"]
        try:
            spot_data = spot_map.get(symbol) if is_intraday else None
            if is_intraday and spot_data is None:
                continue
            df_d, df_w, df_m, _ = scanner.fetch_qfq_daily_with_cache(
                symbol=symbol,
                closed_end_date_str=closed_end_date,
                target_date_str=target_date,
                is_intraday=is_intraday,
                spot_data=spot_data,
                is_backtest=False,
            )
            if df_d is None or df_d.empty:
                continue
            price = _safe_float(df_d.iloc[-1].get("close"), pos.get("buy_price") or 0.0)
            unrealized = (price / float(pos["buy_price"]) - 1.0) if pos.get("buy_price") else None
            hdays = _holding_days_from_df(df_d, pos["buy_time"])
            store.update_position_quote(pos["id"], price, scan_time, unrealized, hdays)
            strategy = {
                "exit_mode": pos.get("exit_mode") or "manual",
                "config": pos.get("strategy_config") or {},
            }
            res = exit_monitor.evaluate_holding(pos, df_d, strategy)
            state = res.get("state") or {}
            store.save_position_state(pos["id"], state)
            if res.get("triggered"):
                reason = res.get("reason") or "卖出信号"
                last_reason = pos.get("sell_signal_reason")
                last_time = str(pos.get("sell_signal_time") or "")[:10]
                today_str = datetime.now().strftime("%Y-%m-%d")
                store.set_sell_signal(pos["id"], reason, price, state, scan_time)
                if last_reason != reason or last_time != today_str:
                    sell_signals += 1
                    store.add_event(
                        pos["id"], symbol, "sell_signal_triggered", price=price,
                        strategy_id=pos["strategy_id"], reason=reason, event_time=scan_time,
                        detail={"trigger_date": res.get("trigger_date"), "state": state},
                    )
                    store.add_notification(
                        "sell_signal",
                        f"卖出信号：{symbol} {pos.get('name') or ''}",
                        f"策略：{pos.get('strategy_name') or ''}，当前价：{price:.2f}，"
                        f"浮盈：{(unrealized or 0)*100:.2f}%，原因：{reason}",
                        symbol=symbol, position_id=pos["id"],
                    )
        except Exception:
            continue
        finally:
            if progress_cb and (j % 10 == 0 or j == len(holdings) - 1):
                try:
                    progress_cb(j + 1, len(holdings))
                except Exception:
                    pass
    return sell_signals


def scan_once(mode="auto", limit=None, trigger_type="manual", progress_cb=None):
    """执行一次完整扫描：买入信号 + 持仓卖出检查。

    返回 summary dict；异常写入 scan_runs 和通知后返回 error 字段。
    """
    store.ensure_default_strategies()
    started_at = _now_str()
    run_id = None
    trade_date = ""
    scan_mode = mode
    try:
        closed_end_date, target_date, is_intraday = scanner.get_market_status(run_mode=mode)
        trade_date = str(target_date)
        run_id = store.create_scan_run(trade_date, scan_mode, trigger_type)
        today_str = datetime.now().strftime("%Y%m%d")
        # auto 模式在非交易日直接跳过，避免把上一个交易日当作今天自动买入
        if mode == "auto" and not is_intraday and str(target_date) != today_str:
            msg = f"今日非交易日（最新交易日 {target_date}），跳过扫描。"
            store.finish_scan_run(run_id, "skipped", message=msg)
            return {"ok": True, "trade_date": trade_date, "message": msg, "buy_signals": 0,
                    "sell_signals": 0, "bought": 0, "skipped": True}
        name_map, pool = _load_name_map()
        strategies = store.list_strategies(enabled_only=True)
        if not strategies:
            store.finish_scan_run(run_id, "success", message="无启用策略")
            return {"ok": True, "trade_date": trade_date, "buy_signals": 0, "sell_signals": 0,
                    "bought": 0, "message": "无启用策略"}
        spot_map = {}
        if is_intraday:
            spot_map = scanner.fetch_intraday_spot_map()
            if not spot_map:
                msg = "实时行情快照获取失败，已中止本次扫描。"
                store.finish_scan_run(run_id, "failed", message=msg)
                store.add_notification("error", "扫描失败", msg)
                return {"ok": False, "trade_date": trade_date, "message": msg, "buy_signals": 0, "sell_signals": 0}
        # 市场环境（模型二市场过滤）所需股票列表：扫描池
        scan_pool = pool.head(int(limit)) if limit else pool
        scan_symbols = [str(c).zfill(6) for c in scan_pool["代码"].tolist()]
        if progress_cb:
            try:
                progress_cb(0, max(1, len(scan_symbols)))
            except Exception:
                pass
        regime_status = _get_market_regime_status(
            strategies, scan_symbols, target_date, is_intraday, spot_map, progress_cb=None
        )
        holdings_before = store.list_positions("holding")
        # 买入扫描自动建仓
        total, sig_count, bought_count, _ = _scan_buy_signals(
            scan_pool, strategies, name_map, closed_end_date, target_date, is_intraday,
            spot_map, regime_status, limit=limit, progress_cb=progress_cb,
        )
        # 卖出扫描（仅扫描扫描开始前已存在的持仓；今日新买入受 T+1 约束不卖）
        sell_count = _scan_sell_signals(
            holdings_before, closed_end_date, target_date, is_intraday, spot_map, progress_cb=None
        )
        msg = f"扫描完成：股票 {total} 只，买入信号 {sig_count} 个，自动买入 {bought_count} 笔，卖出信号 {sell_count} 个"
        if regime_status:
            parts = []
            for (ma, br), r in regime_status.items():
                parts.append(f"等权指数{'放行' if r.get('allow') else '拦截'}(MA{ma}/宽度>{br:.0%}, 当前宽度{r.get('breadth',0):.1%})")
            msg += "；" + "；".join(parts)
        store.finish_scan_run(run_id, "success", total_stocks=total, buy_signals=sig_count,
                              sell_signals=sell_count, message=msg)
        return {
            "ok": True,
            "trade_date": trade_date,
            "is_intraday": is_intraday,
            "closed_end_date": closed_end_date,
            "total_stocks": total,
            "buy_signals": sig_count,
            "bought": bought_count,
            "sell_signals": sell_count,
            "message": msg,
        }
    except Exception as e:
        msg = f"扫描异常：{e}"
        if run_id:
            try:
                store.finish_scan_run(run_id, "failed", message=msg)
            except Exception:
                pass
        try:
            store.add_notification("error", "扫描异常", msg)
        except Exception:
            pass
        return {"ok": False, "trade_date": trade_date, "message": msg, "error": traceback.format_exc()}


def refresh_holding_prices():
    """手动刷新持仓最新价（实时快照优先，休市用本地缓存最后收盘价）。"""
    store.ensure_default_strategies()
    try:
        closed_end_date, target_date, is_intraday = scanner.get_market_status(run_mode="auto")
    except Exception:
        is_intraday = False
        target_date = datetime.now().strftime("%Y%m%d")
        closed_end_date = target_date
    spot_map = scanner.fetch_intraday_spot_map() if is_intraday else {}
    holdings = store.list_positions("holding")
    now = _now_str()
    updated = 0
    for pos in holdings:
        symbol = pos["symbol"]
        price = None
        if is_intraday and symbol in spot_map:
            price = float(spot_map[symbol].get("close", 0) or 0) or None
        if price is None:
            try:
                df = scanner.fetch_qfq_daily_with_cache(
                    symbol=symbol, closed_end_date_str=closed_end_date, target_date_str=target_date,
                    is_intraday=False, spot_data=None, is_backtest=False,
                )[0]
                if df is not None and not df.empty:
                    price = float(df.iloc[-1]["close"])
            except Exception:
                price = None
        if price is None:
            continue
        unreal = (price / float(pos["buy_price"]) - 1.0) if pos.get("buy_price") else None
        store.update_position_quote(pos["id"], price, now, unreal, pos.get("holding_days"))
        updated += 1
    return updated
