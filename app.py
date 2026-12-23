# -*- coding: utf-8 -*-
"""策略组合管理页面（Streamlit）。"""
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import live_scanner
import portfolio_store as store

st.set_page_config(page_title="策略组合管理", page_icon="📈", layout="wide")
store.ensure_default_strategies()


def fmt_pct(x):
    try:
        if x is None or pd.isna(x):
            return "—"
        return f"{float(x) * 100:.2f}%"
    except Exception:
        return "—"


def fmt_price(x):
    try:
        if x is None or pd.isna(x):
            return "—"
        return f"{float(x):.2f}"
    except Exception:
        return "—"


def approx_holding_days(buy_time):
    try:
        d0 = pd.to_datetime(buy_time).normalize()
        today = pd.Timestamp.today().normalize()
        if today < d0:
            return 0
        return max(0, len(pd.bdate_range(d0, today)) - 1)
    except Exception:
        return 0


def render_detail_panel(pid):
    detail = store.get_trade_detail(pid)
    pos = detail["position"]
    events = detail["events"]
    if not pos:
        return
    st.markdown("---")
    st.subheader(f"交易明细：{pos['symbol']} {pos.get('name') or ''}")
    if st.button("关闭明细", key=f"close_detail_{pid}"):
        st.session_state.pop("detail_pid", None)
        st.rerun()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("策略", pos.get("strategy_name") or str(pos.get("strategy_id")))
    c2.metric("买入价 / 卖出价", f"{fmt_price(pos.get('buy_price'))} / {fmt_price(pos.get('sell_price'))}")
    c3.metric("买入时间", str(pos.get("buy_time", "")))
    c4.metric("状态", "持仓中" if pos.get("status") == "holding" else "已卖出")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("当前价/最新价", fmt_price(pos.get("last_price")))
    c6.metric("浮动/实现收益", fmt_pct(pos.get("realized_return") if pos.get("status") == "sold" else pos.get("unrealized_return")))
    c7.metric("持有交易日", pos.get("holding_days") if pos.get("holding_days") is not None else approx_holding_days(pos.get("buy_time")))
    c8.metric("卖出原因", pos.get("sell_reason") or pos.get("sell_signal_reason") or "—")
    if events:
        edf = pd.DataFrame(events)
        show_cols = [c for c in ["event_time", "event_type", "price", "reason", "detail_json"] if c in edf.columns]
        st.dataframe(edf[show_cols], use_container_width=True, hide_index=True)
    else:
        st.info("暂无交易事件记录")


def render_holdings_page():
    st.header("持仓管理")
    if st.session_state.get("last_scan_result"):
        res = st.session_state["last_scan_result"]
        if res.get("ok"):
            st.success(res.get("message", "扫描完成"))
        else:
            st.error(res.get("message", "扫描失败"))

    holdings = store.list_positions("holding")
    col_m1, col_m2, col_m3, col_m4 = st.columns([1, 1, 1, 1])
    col_m1.metric("当前持仓数", len(holdings))
    sell_sig_count = sum(1 for p in holdings if p.get("sell_signal_reason"))
    col_m2.metric("卖出信号数", sell_sig_count)
    avg_ret = np.nanmean([p.get("unrealized_return") for p in holdings]) if holdings else 0.0
    col_m3.metric("平均浮盈", fmt_pct(avg_ret if holdings else 0.0))
    if col_m4.button("刷新持仓行情", use_container_width=True):
        with st.spinner("正在刷新持仓行情..."):
            n = live_scanner.refresh_holding_prices()
        st.success(f"已刷新 {n} 只持仓行情")
        st.rerun()

    if st.session_state.get("sell_pid"):
        pid = st.session_state["sell_pid"]
        pos = store.get_position(pid)
        if pos:
            st.warning(f"确认卖出：{pos['symbol']} {pos.get('name') or ''}（策略：{pos.get('strategy_name') or ''}）")
            with st.form(f"sell_form_{pid}"):
                default_price = float(pos.get("last_price") or pos.get("sell_signal_price") or pos.get("buy_price") or 0)
                sell_price = st.number_input("卖出价", min_value=0.0, value=default_price, step=0.01, format="%.2f")
                default_reason = pos.get("sell_signal_reason") or "手动卖出"
                sell_reason = st.text_input("卖出原因", value=default_reason)
                b1, b2 = st.columns(2)
                submitted = b1.form_submit_button("确认卖出", type="primary", use_container_width=True)
                cancelled = b2.form_submit_button("取消", use_container_width=True)
                if submitted:
                    store.sell_position(pid, float(sell_price), sell_reason or "手动卖出")
                    st.session_state.pop("sell_pid", None)
                    st.session_state.pop("detail_pid", None)
                    st.success("已卖出，并移入已卖出股票列表")
                    st.rerun()
                if cancelled:
                    st.session_state.pop("sell_pid", None)
                    st.rerun()

    if st.session_state.get("detail_pid"):
        render_detail_panel(st.session_state["detail_pid"])

    if not holdings:
        st.info("当前没有持仓。买入信号会在扫描命中后自动加入持仓。")
        return

    header = st.columns([1, 1.6, 2.9, 1.7, 1.1, 1.0, 1.0, 2.0, 1.6])
    for c, label in zip(header, ["股票代码", "股票名称", "策略", "买入时间", "持有时间", "当前价", "当前浮盈", "卖出信号", "操作"]):
        c.markdown(f"**{label}**")
    for p in holdings:
        cols = st.columns([1, 1.6, 2.9, 1.7, 1.1, 1.0, 1.0, 2.0, 1.6])
        cols[0].write(p["symbol"])
        cols[1].write(p.get("name") or "—")
        cols[2].write(p.get("strategy_name") or str(p.get("strategy_id")))
        cols[3].write(str(p.get("buy_time") or ""))
        hd = p.get("holding_days")
        if hd is None:
            hd = approx_holding_days(p.get("buy_time"))
        cols[4].write(f"{hd} 交易日")
        cols[5].write(fmt_price(p.get("last_price") or p.get("buy_price")))
        cols[6].write(fmt_pct(p.get("unrealized_return")))
        if p.get("sell_signal_reason"):
            cols[7].error(f"⚠ {p['sell_signal_reason']}")
        else:
            cols[7].write("正常 / 手动")
        with cols[8]:
            b1, b2 = st.columns(2)
            if b1.button("卖出", key=f"sell_btn_{p['id']}", use_container_width=True):
                st.session_state["sell_pid"] = p["id"]
                st.rerun()
            if b2.button("明细", key=f"detail_btn_{p['id']}", use_container_width=True):
                st.session_state["detail_pid"] = p["id"]
                st.rerun()


def render_strategies_page():
    st.header("策略管理")
    st.caption("所有策略默认启用。扫描时会按启用状态执行所有策略。")
    strategies = store.list_strategies()
    for s in strategies:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([0.8, 3.2, 1.2, 2.0])
            enabled = c1.toggle(
                "启用", value=bool(s.get("enabled")), key=f"strategy_toggle_{s['id']}",
                label_visibility="collapsed",
            )
            if bool(enabled) != bool(s.get("enabled")):
                store.set_strategy_enabled(s["id"], enabled)
                st.rerun()
            c2.markdown(f"**{s['name']}**  \n{s.get('description') or ''}")
            exit_label = {"manual": "手动卖出", "dual": "双模式出场(MA5趋势)", "fixed": "固定TP/SL"}.get(
                s.get("exit_mode"), s.get("exit_mode")
            )
            c3.write(f"出场模式：{exit_label}")
            c4.write("状态：" + ("✅ 启用中" if s.get("enabled") else "⛔ 已停用"))
            with st.expander("查看参数", expanded=False):
                st.json(s.get("config") or {})


def render_signals_page():
    st.header("买入信号")
    st.caption("扫描命中后自动加入持仓；当日同一股票同一策略只记录一次信号。")
    with store.get_conn() as conn:
        rows = conn.execute(
            """SELECT sig.*, s.name AS strategy_name FROM signals sig
               LEFT JOIN strategies s ON sig.strategy_id=s.id
               ORDER BY sig.id DESC LIMIT 300"""
        ).fetchall()
    data = [dict(r) for r in rows]
    if not data:
        st.info("暂无买入信号。")
        return
    df = pd.DataFrame(data)
    df = df.rename(columns={
        "trade_date": "信号日", "scan_time": "扫描时间", "symbol": "股票代码", "name": "股票名称",
        "strategy_name": "策略", "signal_price": "信号价", "pct_chg": "涨跌幅(%)",
        "status": "状态", "reason": "触发条件",
    })
    show_cols = ["信号日", "扫描时间", "股票代码", "股票名称", "策略", "信号价", "涨跌幅(%)", "状态", "触发条件"]
    st.dataframe(df[[c for c in show_cols if c in df.columns]], use_container_width=True, hide_index=True)


def render_sold_page():
    st.header("已卖出股票")
    sold = store.list_positions("sold")
    if st.session_state.get("detail_pid"):
        render_detail_panel(st.session_state["detail_pid"])
    if not sold:
        st.info("暂无已卖出股票。")
        return
    header = st.columns([1, 1.6, 2.9, 1.6, 1.6, 1.0, 1.0, 1.6, 1.5])
    for c, label in zip(header, ["股票代码", "股票名称", "策略", "买入时间", "卖出时间", "买入价", "卖出价", "实现收益", "操作"]):
        c.markdown(f"**{label}**")
    for p in sold:
        cols = st.columns([1, 1.6, 2.9, 1.6, 1.6, 1.0, 1.0, 1.6, 1.5])
        cols[0].write(p["symbol"])
        cols[1].write(p.get("name") or "—")
        cols[2].write(p.get("strategy_name") or str(p.get("strategy_id")))
        cols[3].write(str(p.get("buy_time") or ""))
        cols[4].write(str(p.get("sell_time") or ""))
        cols[5].write(fmt_price(p.get("buy_price")))
        cols[6].write(fmt_price(p.get("sell_price")))
        cols[7].write(fmt_pct(p.get("realized_return")))
        if cols[8].button("交易明细", key=f"sold_detail_{p['id']}", use_container_width=True):
            st.session_state["detail_pid"] = p["id"]
            st.rerun()
        if p.get("sell_reason"):
            st.caption(f"卖出原因：{p['sell_reason']}")


def render_notifications_page():
    st.header("通知中心")
    c1, c2 = st.columns([1, 1])
    if c1.button("全部标记已读", use_container_width=True):
        store.mark_notifications_read()
        st.rerun()
    c2.metric("未读通知", store.unread_notification_count())
    notifs = store.list_notifications(limit=300)
    if not notifs:
        st.info("暂无通知。")
        return
    rows = []
    for n in notifs:
        rows.append({
            "时间": n["created_at"],
            "类型": {"buy": "买入信号", "sell": "卖出", "sell_signal": "卖出信号", "error": "异常"}.get(n["ntype"], n["ntype"]),
            "标题": n["title"],
            "内容": n["message"],
            "状态": "未读" if not n["is_read"] else "已读",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_scan_logs_page():
    st.header("扫描日志 / 定时任务")
    st.caption("收盘前 30 分钟（14:30）定时任务执行命令：")
    st.code("python run_daily_scan.py --mode auto", language="bash")
    st.caption("Windows 任务计划程序可设置每个交易日 14:30 执行上面的命令；也可直接点击左侧“立即扫描”手动触发。")
    runs = store.list_scan_runs(limit=200)
    if not runs:
        st.info("暂无扫描记录。")
        return
    df = pd.DataFrame(runs)
    df = df.rename(columns={
        "trade_date": "交易日", "scan_mode": "模式", "trigger_type": "触发方式",
        "started_at": "开始时间", "finished_at": "结束时间", "status": "状态",
        "total_stocks": "股票数", "buy_signals": "买入信号", "sell_signals": "卖出信号", "message": "说明",
    })
    show_cols = ["交易日", "模式", "触发方式", "开始时间", "结束时间", "状态", "股票数", "买入信号", "卖出信号", "说明"]
    st.dataframe(df[[c for c in show_cols if c in df.columns]], use_container_width=True, hide_index=True)


def main():
    st.sidebar.title("策略组合管理")
    unread = store.unread_notification_count()
    nav_options = ["持仓管理", "策略管理", "买入信号", "已卖出股票", "通知中心", "扫描日志"]
    if unread > 0:
        nav_options = ["持仓管理", "策略管理", "买入信号", "已卖出股票", f"通知中心 ({unread})", "扫描日志"]
    page = st.sidebar.radio("导航", nav_options)
    page_clean = page.split(" (")[0]

    st.sidebar.markdown("---")
    st.sidebar.caption(f"当前时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    runs = store.list_scan_runs(limit=1)
    if runs:
        r0 = runs[0]
        st.sidebar.caption(f"最近扫描：{r0.get('finished_at') or r0.get('started_at')}  {r0.get('status')}")
    if st.sidebar.button("立即扫描", type="primary", use_container_width=True):
        with st.spinner("正在扫描全市场（买入信号 + 持仓卖出规则）..."):
            res = live_scanner.scan_once(mode="auto", trigger_type="manual")
        st.session_state["last_scan_result"] = res
        st.rerun()
    st.sidebar.caption("每日 14:30 可配置 Windows 任务计划程序执行 `python run_daily_scan.py --mode auto`")

    if page_clean == "持仓管理":
        render_holdings_page()
    elif page_clean == "策略管理":
        render_strategies_page()
    elif page_clean == "买入信号":
        render_signals_page()
    elif page_clean == "已卖出股票":
        render_sold_page()
    elif page_clean == "通知中心":
        render_notifications_page()
    elif page_clean == "扫描日志":
        render_scan_logs_page()


if __name__ == "__main__":
    main()
