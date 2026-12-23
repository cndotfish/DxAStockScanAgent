# -*- coding: utf-8 -*-
"""策略组合管理 SQLite 数据层。"""
import json
import os
import sqlite3
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.environ.get("PORTFOLIO_DB", os.path.join(DATA_DIR, "portfolio.db"))


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


DEFAULT_STRATEGIES = [
    {
        "key": "model1",
        "name": "模型一 单阳点火_次日缩量低吸",
        "model_key": "model_single_yang",
        "exit_mode": "manual",
        "description": "TCL/小商品城型：单阳点火后次日缩量低吸，大周期底部共振。",
        "config": {},
    },
    {
        "key": "model2",
        "name": "模型二 倍量大阳_两日缩量回踩(最优组合)",
        "model_key": "model_double_volume",
        "exit_mode": "dual",
        "description": "森麒麟型：月线方案A + 4条日线健康度过滤 + amp10 + MA60/宽度40%市场过滤；双模式出场。",
        "config": {
            "min_amp": 10,
            "market_filter": True,
            "mf_ma": 60,
            "mf_breadth": 0.4,
            "exit_mode": "dual",
            "tp_pct": 7,
            "sl_pct": 3,
            "obs_days": 3,
            "base_max_hold": 20,
            "trend_close_gain_pct": 4,
            "trend_max_hold": 40,
        },
    },
    {
        "key": "model3",
        "name": "模型三 超跌底部_放量首站MA5",
        "model_key": "model_oversold_ma5",
        "exit_mode": "manual",
        "description": "云图控股型：超跌后放量首次站上MA5，大周期低位。",
        "config": {},
    },
    {
        "key": "model4",
        "name": "模型四 上升趋势回调_单针探底",
        "model_key": "model_uptrend_pullback",
        "exit_mode": "fixed",
        "description": "仙鹤股份型：月线多头结构 + 周线趋势 + 日线缩量回调买点；TP+20%/SL-11%/持有20天。",
        "config": {
            "exit_mode": "fixed",
            "tp_pct": 20,
            "sl_pct": 11,
            "max_hold": 20,
        },
    },
]


def init_db():
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS strategies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                model_key TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                exit_mode TEXT NOT NULL DEFAULT 'manual',
                description TEXT,
                config_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_date TEXT NOT NULL,
                scan_time TEXT NOT NULL,
                symbol TEXT NOT NULL,
                name TEXT,
                strategy_id INTEGER NOT NULL,
                signal_price REAL,
                pct_chg REAL,
                reason TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                UNIQUE(trade_date, symbol, strategy_id)
            );
            CREATE TABLE IF NOT EXISTS positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                name TEXT,
                strategy_id INTEGER NOT NULL,
                signal_id INTEGER,
                buy_time TEXT NOT NULL,
                buy_price REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'holding',
                exit_state_json TEXT NOT NULL DEFAULT '{}',
                last_price REAL,
                last_price_time TEXT,
                unrealized_return REAL,
                holding_days INTEGER,
                sell_signal_reason TEXT,
                sell_signal_time TEXT,
                sell_signal_price REAL,
                sell_time TEXT,
                sell_price REAL,
                sell_reason TEXT,
                realized_return REAL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trade_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                position_id INTEGER,
                symbol TEXT,
                event_type TEXT NOT NULL,
                event_time TEXT NOT NULL,
                price REAL,
                strategy_id INTEGER,
                reason TEXT,
                detail_json TEXT
            );
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                ntype TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT,
                symbol TEXT,
                position_id INTEGER,
                signal_id INTEGER,
                is_read INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS scan_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_date TEXT,
                scan_mode TEXT,
                trigger_type TEXT,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT,
                total_stocks INTEGER DEFAULT 0,
                buy_signals INTEGER DEFAULT 0,
                sell_signals INTEGER DEFAULT 0,
                message TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_signals_date ON signals(trade_date);
            CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status);
            CREATE INDEX IF NOT EXISTS idx_notifications_read ON notifications(is_read);
            """
        )


def ensure_default_strategies():
    init_db()
    now = _now()
    with get_conn() as conn:
        for st in DEFAULT_STRATEGIES:
            row = conn.execute("SELECT id FROM strategies WHERE key=?", (st["key"],)).fetchone()
            if row is None:
                conn.execute(
                    """INSERT INTO strategies(key,name,model_key,enabled,exit_mode,description,config_json,created_at,updated_at)
                       VALUES(?,?,?,1,?,?,?,?,?)""",
                    (
                        st["key"], st["name"], st["model_key"], st["exit_mode"],
                        st["description"], json.dumps(st["config"], ensure_ascii=False), now, now,
                    ),
                )


def _row_dict(row):
    if row is None:
        return None
    d = dict(row)
    if "config_json" in d:
        try:
            d["config"] = json.loads(d["config_json"] or "{}")
        except Exception:
            d["config"] = {}
    if "exit_state_json" in d:
        try:
            d["exit_state"] = json.loads(d["exit_state_json"] or "{}")
        except Exception:
            d["exit_state"] = {}
    return d


def list_strategies(enabled_only=False):
    ensure_default_strategies()
    q = "SELECT * FROM strategies"
    if enabled_only:
        q += " WHERE enabled=1"
    q += " ORDER BY id"
    with get_conn() as conn:
        rows = conn.execute(q).fetchall()
    return [_row_dict(r) for r in rows]


def get_strategy(strategy_id=None, key=None):
    ensure_default_strategies()
    with get_conn() as conn:
        if strategy_id is not None:
            row = conn.execute("SELECT * FROM strategies WHERE id=?", (strategy_id,)).fetchone()
        else:
            row = conn.execute("SELECT * FROM strategies WHERE key=?", (key,)).fetchone()
    return _row_dict(row)


def set_strategy_enabled(strategy_id, enabled):
    with get_conn() as conn:
        conn.execute(
            "UPDATE strategies SET enabled=?, updated_at=? WHERE id=?",
            (1 if enabled else 0, _now(), strategy_id),
        )


def update_strategy_config(strategy_id, config):
    with get_conn() as conn:
        conn.execute(
            "UPDATE strategies SET config_json=?, updated_at=? WHERE id=?",
            (json.dumps(config, ensure_ascii=False), _now(), strategy_id),
        )


def add_event(position_id, symbol, event_type, price=None, strategy_id=None, reason=None, detail=None, event_time=None):
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO trade_events(position_id,symbol,event_type,event_time,price,strategy_id,reason,detail_json)
               VALUES(?,?,?,?,?,?,?,?)""",
            (position_id, symbol, event_type, event_time or _now(), price, strategy_id, reason,
             json.dumps(detail or {}, ensure_ascii=False)),
        )


def add_notification(ntype, title, message="", symbol=None, position_id=None, signal_id=None):
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO notifications(created_at,ntype,title,message,symbol,position_id,signal_id,is_read)
               VALUES(?,?,?,?,?,?,?,0)""",
            (_now(), ntype, title, message, symbol, position_id, signal_id),
        )


def has_open_position(symbol):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id FROM positions WHERE symbol=? AND status='holding' LIMIT 1", (symbol,)
        ).fetchone()
    return row is not None


def has_signal(trade_date, symbol, strategy_id):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id FROM signals WHERE trade_date=? AND symbol=? AND strategy_id=? LIMIT 1",
            (trade_date, symbol, strategy_id),
        ).fetchone()
    return row is not None


def record_signal(trade_date, scan_time, symbol, name, strategy_id, signal_price, pct_chg, reason,
                  status="pending"):
    """插入信号；若同日同股同策略已存在则返回 (None, False)。"""
    now = _now()
    with get_conn() as conn:
        try:
            cur = conn.execute(
                """INSERT INTO signals(trade_date,scan_time,symbol,name,strategy_id,signal_price,pct_chg,reason,status,created_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (trade_date, scan_time, symbol, name, strategy_id, signal_price, pct_chg, reason, status, now),
            )
            return cur.lastrowid, True
        except sqlite3.IntegrityError:
            return None, False


def create_position_from_signal(signal_id, trade_date, scan_time, symbol, name, strategy_id,
                                buy_price, reason=""):
    """自动买入：写入持仓并更新信号状态为 bought。返回 position_id。"""
    now = _now()
    with get_conn() as conn:
        st_row = conn.execute("SELECT name FROM strategies WHERE id=?", (strategy_id,)).fetchone()
        strategy_name = st_row["name"] if st_row else str(strategy_id)
        conn.execute("UPDATE signals SET status='bought' WHERE id=?", (signal_id,))
        cur = conn.execute(
            """INSERT INTO positions(symbol,name,strategy_id,signal_id,buy_time,buy_price,status,
                                     last_price,last_price_time,unrealized_return,holding_days,created_at,updated_at)
               VALUES(?,?,?,?,?,?,'holding',?,?,0,0,?,?)""",
            (symbol, name, strategy_id, signal_id, scan_time, buy_price, buy_price, scan_time, now, now),
        )
        pid = cur.lastrowid
        conn.execute(
            """INSERT INTO trade_events(position_id,symbol,event_type,event_time,price,strategy_id,reason,detail_json)
               VALUES(?,?,?,?,?,?,?,?)""",
            (pid, symbol, "buy_confirmed", scan_time, buy_price, strategy_id, reason,
             json.dumps({"trade_date": trade_date, "auto": True}, ensure_ascii=False)),
        )
        conn.execute(
            """INSERT INTO notifications(created_at,ntype,title,message,symbol,position_id,signal_id,is_read)
               VALUES(?,?,?,?,?,?,?,0)""",
            (now, "buy", f"买入信号：{symbol} {name or ''}",
             f"策略：{strategy_name}，信号价：{buy_price:.2f}，已自动加入持仓。", symbol, pid, signal_id),
        )
    return pid


def list_positions(status="holding"):
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT p.*, s.name AS strategy_name, s.key AS strategy_key, s.model_key, s.exit_mode, s.config_json
               FROM positions p LEFT JOIN strategies s ON p.strategy_id=s.id
               WHERE p.status=? ORDER BY p.buy_time DESC, p.id DESC""",
            (status,),
        ).fetchall()
    out = []
    for r in rows:
        d = _row_dict(r)
        d["strategy_config"] = d.pop("config", {})
        d.pop("config_json", None)
        out.append(d)
    return out


def get_position(position_id):
    with get_conn() as conn:
        row = conn.execute(
            """SELECT p.*, s.name AS strategy_name, s.key AS strategy_key, s.model_key, s.exit_mode, s.config_json
               FROM positions p LEFT JOIN strategies s ON p.strategy_id=s.id WHERE p.id=?""",
            (position_id,),
        ).fetchone()
    d = _row_dict(row)
    if d:
        d["strategy_config"] = d.pop("config", {})
        d.pop("config_json", None)
    return d


def update_position_quote(position_id, price, price_time=None, unrealized_return=None, holding_days=None):
    with get_conn() as conn:
        conn.execute(
            """UPDATE positions SET last_price=?, last_price_time=?, unrealized_return=COALESCE(?,unrealized_return),
               holding_days=COALESCE(?,holding_days), updated_at=? WHERE id=?""",
            (price, price_time or _now(), unrealized_return, holding_days, _now(), position_id),
        )


def set_sell_signal(position_id, reason, price, state=None, signal_time=None):
    st = _now()
    with get_conn() as conn:
        conn.execute(
            """UPDATE positions SET sell_signal_reason=?, sell_signal_time=?, sell_signal_price=?,
               exit_state_json=?, updated_at=? WHERE id=?""",
            (reason, signal_time or st, price, json.dumps(state or {}, ensure_ascii=False), st, position_id),
        )


def save_position_state(position_id, state):
    with get_conn() as conn:
        conn.execute(
            "UPDATE positions SET exit_state_json=?, updated_at=? WHERE id=?",
            (json.dumps(state or {}, ensure_ascii=False), _now(), position_id),
        )


def sell_position(position_id, sell_price, sell_reason="手动卖出", sell_time=None, notify=True):
    pos = get_position(position_id)
    if not pos or pos["status"] != "holding":
        return None
    st = sell_time or _now()
    realized = (float(sell_price) / float(pos["buy_price"]) - 1.0) if pos["buy_price"] else None
    with get_conn() as conn:
        conn.execute(
            """UPDATE positions SET status='sold', sell_time=?, sell_price=?, sell_reason=?, realized_return=?,
               last_price=?, last_price_time=?, updated_at=? WHERE id=?""",
            (st, sell_price, sell_reason, realized, sell_price, st, _now(), position_id),
        )
        conn.execute(
            """INSERT INTO trade_events(position_id,symbol,event_type,event_time,price,strategy_id,reason,detail_json)
               VALUES(?,?,?,?,?,?,?,?)""",
            (position_id, pos["symbol"], "sell_confirmed", st, sell_price, pos["strategy_id"], sell_reason,
             json.dumps({"realized_return": realized}, ensure_ascii=False)),
        )
        if notify:
            conn.execute(
                """INSERT INTO notifications(created_at,ntype,title,message,symbol,position_id,signal_id,is_read)
                   VALUES(?,?,?,?,?,?,?,0)""",
                (_now(), "sell", f"已卖出：{pos['symbol']} {pos['name'] or ''}",
                 f"卖出价：{sell_price:.2f}，收益：{(realized or 0)*100:.2f}%，原因：{sell_reason}",
                 pos["symbol"], position_id, None),
            )
    return realized


def list_notifications(limit=200, unread_only=False):
    q = "SELECT * FROM notifications"
    if unread_only:
        q += " WHERE is_read=0"
    q += " ORDER BY id DESC LIMIT ?"
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(q, (limit,)).fetchall()]


def unread_notification_count():
    with get_conn() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM notifications WHERE is_read=0").fetchone()
    return int(row["c"]) if row else 0


def mark_notifications_read(ids=None):
    with get_conn() as conn:
        if ids:
            qs = ",".join("?" for _ in ids)
            conn.execute(f"UPDATE notifications SET is_read=1 WHERE id IN ({qs})", list(ids))
        else:
            conn.execute("UPDATE notifications SET is_read=1 WHERE is_read=0")


def list_events(position_id):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM trade_events WHERE position_id=? ORDER BY id", (position_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_trade_detail(position_id):
    pos = get_position(position_id)
    events = list_events(position_id)
    return {"position": pos, "events": events}


def create_scan_run(trade_date, scan_mode, trigger_type):
    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO scan_runs(trade_date,scan_mode,trigger_type,started_at,status)
               VALUES(?,?,?,?,'running')""",
            (trade_date, scan_mode, trigger_type, _now()),
        )
        return cur.lastrowid


def finish_scan_run(run_id, status, total_stocks=0, buy_signals=0, sell_signals=0, message=""):
    with get_conn() as conn:
        conn.execute(
            """UPDATE scan_runs SET finished_at=?, status=?, total_stocks=?, buy_signals=?, sell_signals=?,
               message=? WHERE id=?""",
            (_now(), status, total_stocks, buy_signals, sell_signals, message, run_id),
        )


def list_scan_runs(limit=100):
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM scan_runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()]
