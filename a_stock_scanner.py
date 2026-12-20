import os
import time
import warnings
from datetime import datetime, timedelta
import akshare as ak
import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ==================== 参数配置区 ====================
REQUEST_SLEEP = 0.20             # 接口请求间隔（秒）
TEST_LIMIT = None                # 设为 None 扫描全市场（如需调试可改为 100）
CACHE_DIR = "kline_cache"        # 本地日线缓存目录
HISTORY_DAYS = 550               # 历史数据保留/首次拉取天数（约1.5年）
INCREMENTAL_OVERLAP_DAYS = 10    # 增量更新回溯重叠天数（用于校验前复权除权除息变化）
# ====================================================


def ensure_cache_dir():
    os.makedirs(CACHE_DIR, exist_ok=True)


def get_market_status():
    """
    自动识别当前市场运行模式与基准日期：
1. 获取交易日历（截至今日的有效交易日列表）。
2. 判断当前是否为交易日的盘中时段（09:15 ~ 15:05）：
  - 盘中模式 (is_intraday=True)：历史缓存锁定至【上一已收盘交易日】，今日数据通过全市场实时快照一次性拼接入内存，10秒内完成扫描且不污染本地缓存。
  - 盘后/休市模式 (is_intraday=False)：目标日期锁定为【最新已收盘交易日】，命中缓存零网络请求；若未更新则走常规增量拉取并落盘。
    """
    now = datetime.now()
    today_str = now.strftime("%Y%m%d")

    valid_dates = []
    try:
        df_cal = ak.tool_trade_date_hist_sina()
        cal_dates = sorted(pd.to_datetime(df_cal["trade_date"]).dt.strftime("%Y%m%d").tolist())
        valid_dates = [d for d in cal_dates if d <= today_str]
    except Exception:
        pass

    if len(valid_dates) < 2:
        start_str = (now - timedelta(days=15)).strftime("%Y%m%d")
        df_idx = ak.stock_zh_a_hist_tx(
            symbol="sh000001",
            start_date=start_str,
            end_date=today_str,
            adjust="",
        )
        if df_idx is not None and not df_idx.empty:
            valid_dates = sorted(pd.to_datetime(df_idx["date"]).dt.strftime("%Y%m%d").unique())

    if not valid_dates:
        return today_str, today_str, False

    latest_trade_day = valid_dates[-1]
    prev_trade_day = valid_dates[-2] if len(valid_dates) >= 2 else latest_trade_day

    is_trading_day = (latest_trade_day == today_str)
    current_minutes = now.hour * 60 + now.minute
    is_intraday_time = (9 * 60 + 15) <= current_minutes < (15 * 60 + 5)

    if is_trading_day and is_intraday_time:
        print(f"【盘中极速模式】当前时间 {now.strftime('%H:%M')}，历史缓存对齐至上一收盘日({prev_trade_day})，今日({today_str})采用全市场实时快照动态拼接！")
        return prev_trade_day, today_str, True
    else:
        print(f"【盘后/休市模式】目标已收盘交易日: {latest_trade_day}")
        return latest_trade_day, latest_trade_day, False


def fetch_intraday_spot_map():
    """
    盘中一次性拉取全市场A股实时行情快照（耗时约2~3秒），构建 {股票代码: 当日OHLCV字典} 映射。
    """
    print("正在拉取全市场实时行情快照（用于尾盘动态合成当日K线）...")
    try:
        df_spot = ak.stock_zh_a_spot_em()
        if df_spot is None or df_spot.empty:
            return {}

        spot_map = {}
        for _, row in df_spot.iterrows():
            code = str(row.get("代码", "")).strip()
            price = row.get("最新价")
            open_p = row.get("今开")
            high_p = row.get("最高")
            low_p = row.get("最低")
            vol = row.get("成交量")
            amount = row.get("成交额")

            if pd.isna(price) or pd.isna(open_p) or float(price) <= 0 or float(open_p) <= 0:
                continue

            spot_map[code] = {
                "open": float(open_p),
                "close": float(price),
                "high": float(high_p) if pd.notna(high_p) else float(price),
                "low": float(low_p) if pd.notna(low_p) else float(price),
                "volume": float(vol) if pd.notna(vol) else 0.0,
                "amount": float(amount) if pd.notna(amount) else 0.0,
            }
        print(f"实时行情快照加载成功，共获取 {len(spot_map)} 只有效交易股票数据。")
        return spot_map
    except Exception as e:
        print(f"实时快照拉取异常({e})，将回退至单只增量请求模式。")
        return {}


def get_base_stock_pool():
    """第一层过滤：获取A股基础股票代码列表"""
    print("正在拉取A股基础股票代码列表...")
    df_code = ak.stock_info_a_code_name()
    df_code = df_code[~df_code["name"].str.contains("ST|退", na=False)]
    df_code = df_code[~df_code["code"].str.startswith(("8", "4", "92"))]
    df_code = df_code.rename(columns={"code": "代码", "name": "名称"})
    print(f"基础池加载完成，共 {len(df_code)} 只股票")
    return df_code.reset_index(drop=True)


def add_prefix(symbol):
    return f"sh{symbol}" if symbol.startswith(("60", "68")) else f"sz{symbol}"


def calc_indicators(df):
    """计算日线均线、MACD 与 KDJ"""
    df["pct_chg"] = df["close"].pct_change() * 100
    df["MA5"] = df["close"].rolling(5).mean()
    df["MA10"] = df["close"].rolling(10).mean()
    df["MA20"] = df["close"].rolling(20).mean()

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["DIF"] = ema12 - ema26
    df["DEA"] = df["DIF"].ewm(span=9, adjust=False).mean()
    df["MACD"] = (df["DIF"] - df["DEA"]) * 2

    low_9 = df["low"].rolling(9).min()
    high_9 = df["high"].rolling(9).max()
    rsv = (df["close"] - low_9) / (high_9 - low_9) * 100
    df["K"] = rsv.ewm(com=2, adjust=False).mean()
    df["D"] = df["K"].ewm(com=2, adjust=False).mean()
    df["J"] = 3 * df["K"] - 2 * df["D"]
    return df


def _fetch_raw_qfq(symbol, start_date, end_date):
    """底层接口拉取前复权原始日线"""
    tx_symbol = add_prefix(symbol)
    df = ak.stock_zh_a_hist_tx(
        symbol=tx_symbol,
        start_date=start_date,
        end_date=end_date,
        adjust="qfq",
    )
    if df is None or df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    return df


def fetch_qfq_daily_with_cache(symbol, closed_end_date_str, target_date_str, is_intraday, spot_data=None):
    """
    带本地缓存、盘后增量更新与盘中实时拼接的日线获取函数
    """
    cache_path = os.path.join(CACHE_DIR, f"{symbol}.pkl")
    start_full_str = (datetime.strptime(closed_end_date_str, "%Y%m%d") - timedelta(days=HISTORY_DAYS)).strftime("%Y%m%d")
    did_request = False

    df_d = None
    if os.path.exists(cache_path):
        try:
            df_cached = pd.read_pickle(cache_path)
            if df_cached is not None and not df_cached.empty:
                last_cached_dt = pd.to_datetime(df_cached["date"].max())
                last_cached_str = last_cached_dt.strftime("%Y%m%d")

                if last_cached_str >= closed_end_date_str:
                    df_d = df_cached
                else:
                    inc_start_dt = last_cached_dt - timedelta(days=INCREMENTAL_OVERLAP_DAYS)
                    inc_start_str = inc_start_dt.strftime("%Y%m%d")
                    df_inc = _fetch_raw_qfq(symbol, inc_start_str, closed_end_date_str)
                    did_request = True

                    if df_inc is not None and not df_inc.empty:
                        overlap = pd.merge(
                            df_cached[["date", "close"]],
                            df_inc[["date", "close"]],
                            on="date",
                            suffixes=("_old", "_new"),
                        )
                        need_full_refresh = False
                        if not overlap.empty:
                            max_diff = (overlap["close_old"] - overlap["close_new"]).abs().max()
                            if max_diff > 0.02:
                                need_full_refresh = True

                        if need_full_refresh:
                            time.sleep(REQUEST_SLEEP)
                            df_d = _fetch_raw_qfq(symbol, start_full_str, closed_end_date_str)
                        else:
                            df_merged = pd.concat([df_cached, df_inc], ignore_index=True)
                            df_merged = (
                                df_merged.sort_values("date")
                                .drop_duplicates(subset=["date"], keep="last")
                                .reset_index(drop=True)
                            )
                            cutoff_dt = pd.to_datetime(start_full_str)
                            df_d = df_merged[df_merged["date"] >= cutoff_dt].reset_index(drop=True)
                    else:
                        df_d = df_cached
        except Exception:
            df_d = None

    if df_d is None:
        df_d = _fetch_raw_qfq(symbol, start_full_str, closed_end_date_str)
        did_request = True

    if df_d is None or len(df_d) < 60:
        return None, None, None, did_request

    if did_request:
        base_cols = [c for c in ["date", "open", "close", "high", "low", "volume", "amount"] if c in df_d.columns]
        df_d[base_cols].to_pickle(cache_path)

    df_work = df_d.copy()

    if is_intraday:
        if spot_data is None:
            return None, None, None, did_request
        today_dt = pd.to_datetime(target_date_str)
        df_work = df_work[df_work["date"] < today_dt].copy()
        new_row = {
            "date": today_dt,
            "open": spot_data["open"],
            "close": spot_data["close"],
            "high": spot_data["high"],
            "low": spot_data["low"],
            "volume": spot_data["volume"],
            "amount": spot_data["amount"],
        }
        df_work = pd.concat([df_work, pd.DataFrame([new_row])], ignore_index=True)

    df_work = calc_indicators(df_work)
    df_idx = df_work.set_index("date")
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
    return df_work, df_w, df_m, did_request


def check_monthly_and_weekly(df_w, df_m):
    """大周期过滤：月线底部止跌 + 周线企稳"""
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


def check_core_buy_signal(df_d):
    """
    核心买点模型（三大实战模型并联）：
- 模型一：单阳点火_次日缩量低吸（TCL/小商品城型 - 趋势启动初段）
- 模型二：倍量大阳_两日缩量回踩（森麒麟型 - 强势突破洗盘）
- 模型三：超跌底部_放量首站MA5（云图控股型 - 深水区底部拐点）
    """
    df = df_d.iloc[-40:].reset_index(drop=True)
    if len(df) < 25:
        return None

    t0 = df.iloc[-1]  # 今天（买点日）
    t1 = df.iloc[-2]  # 昨天
    t2 = df.iloc[-3]  # 前天
    recent_low = df.iloc[-20:-2]["low"].min()

    # =========================================================================
    # 大类 A：趋势启动后的缩量回踩低吸（要求 MA5 > MA20，MACD红柱，今日缩量）
    # =========================================================================
    trend_cond = (
        (t0["close"] >= t0["MA5"] * 0.995)
        and (t0["MA5"] > t0["MA20"])
        and (t0["MACD"] > 0 and t0["DIF"] < 0.15 and t0["DIF"] > t1["DIF"])
        and (-3.2 <= t0["pct_chg"] <= 1.5)
    )

    if trend_cond:
        # 模型 1：昨天(T-1)放量阳线点火，今天(T0)缩量整固/单阴回踩（TCL/小商品城型）
        vol_ma5_t1 = df.iloc[-7:-2]["amount"].mean()
        m1_fire = (t1["pct_chg"] >= 2.2) and (t1["amount"] >= vol_ma5_t1 * 1.45)
        m1_pullback = (t0["amount"] < t1["amount"] * 0.95) and (t0["close"] >= (t1["open"] + t1["close"]) / 2)
        m1_bottom = t0["low"] > recent_low

        if m1_fire and m1_pullback and m1_bottom:
            return "单阳点火_次日缩量低吸(TCL/小商品城型)"

        # 模型 2：前天(T-2)倍量大阳点火，昨天与今天连续2日缩量回踩（森麒麟型）
        vol_ma5_t2 = df.iloc[-8:-3]["amount"].mean()
        m2_fire = (t2["pct_chg"] >= 4.0) and (t2["amount"] >= vol_ma5_t2 * 1.7)
        m2_pb1 = (-3.0 <= t1["pct_chg"] <= 0.5) and (t1["amount"] < t2["amount"] * 0.70)
        m2_pb0 = (-3.0 <= t0["pct_chg"] <= 0.5) and (t0["amount"] < t1["amount"] * 0.95)
        m2_support = (t0["close"] >= (t2["open"] + t2["close"]) / 2) and (t0["low"] > recent_low)

        if m2_fire and m2_pb1 and m2_pb0 and m2_support:
            return "倍量大阳_两日缩量回踩(森麒麟型)"

    # =========================================================================
    # 大类 B：超跌底部拐点进攻（云图控股 2026-07-21 型）
    # 特征：深水超跌(MA5 < MA20) + 连续两日止跌回升 + 温和放量首日站上MA5 + MACD绿柱连缩 + KDJ低位金叉
    # =========================================================================
    vol_ma5_t0 = df.iloc[-6:-1]["amount"].mean()
    m3_oversold = (t0["MA5"] < t0["MA20"]) and (t0["close"] <= t0["MA20"] * 0.96)
    m3_break_ma5 = (
        (t1["close"] <= t1["MA5"])
        and (t0["close"] > t0["MA5"])
        and (1.5 <= t0["pct_chg"] <= 5.0)
        and (t1["pct_chg"] > -1.0)
    )
    m3_vol_up = (t0["amount"] > t1["amount"] > t2["amount"]) and (t0["amount"] >= vol_ma5_t0 * 1.2)
    m3_macd = (t0["DIF"] < -0.10) and (t0["DIF"] > t1["DIF"]) and (t0["MACD"] > t1["MACD"] > t2["MACD"])
    m3_kdj = (t0["K"] < 35) and (t0["J"] > t0["K"] > t0["D"]) and (t1["J"] <= t1["D"] + 2.0)

    if m3_oversold and m3_break_ma5 and m3_vol_up and m3_macd and m3_kdj:
        return "超跌底部_放量首站MA5(云图控股型)"

    return None


def run_scanner():
    ensure_cache_dir()
    closed_end_date, target_date, is_intraday = get_market_status()

    spot_map = {}
    if is_intraday:
        spot_map = fetch_intraday_spot_map()
        if not spot_map:
            print("警告：未能获取实时快照，自动回退为扫描上一收盘日数据。")
            is_intraday = False
            target_date = closed_end_date

    pool = get_base_stock_pool()
    if TEST_LIMIT:
        pool = pool.head(TEST_LIMIT)
        print(f"【调试模式】仅扫描前 {TEST_LIMIT} 只股票...")

    candidates = []
    cache_hit_count = 0
    net_req_count = 0

    mode_tag = "尾盘实时" if is_intraday else "盘后收盘"
    print(f"开始执行【{mode_tag}】精准共振买点扫描（买点日期: {target_date}，缓存目录: ./{CACHE_DIR}/）...")

    for _, row in tqdm(pool.iterrows(), total=len(pool)):
        symbol = row["代码"]
        name = row["名称"]

        try:
            spot_data = spot_map.get(symbol) if is_intraday else None
            if is_intraday and spot_data is None:
                continue

            df_d, df_w, df_m, did_request = fetch_qfq_daily_with_cache(
                symbol=symbol,
                closed_end_date_str=closed_end_date,
                target_date_str=target_date,
                is_intraday=is_intraday,
                spot_data=spot_data,
            )
            if did_request:
                net_req_count += 1
                time.sleep(REQUEST_SLEEP)
            else:
                cache_hit_count += 1

            if df_d is None:
                continue

            # 1. 核心日线买点匹配
            pattern_name = check_core_buy_signal(df_d)
            if not pattern_name:
                continue

            # 2. 月线与周线底部确认
            mw_ok, mw_info = check_monthly_and_weekly(df_w, df_m)
            if not mw_ok:
                continue

            latest = df_d.iloc[-1]
            candidates.append({
                "代码": symbol,
                "名称": name,
                "最新价": round(latest["close"], 2),
                "今日涨跌幅(%)": round(latest["pct_chg"], 2),
                "匹配买点模型": pattern_name,
                "MACD_DIF": round(latest["DIF"], 3),
                "KDJ_J值": round(latest["J"], 1),
                "大周期位置": mw_info,
            })
        except Exception:
            continue

    print(f"数据统计：命中纯本地缓存 {cache_hit_count} 只，发起增量/全量网络请求 {net_req_count} 只。")

    if candidates:
        df_res = pd.DataFrame(candidates)
        df_res = df_res.sort_values(by=["匹配买点模型", "今日涨跌幅(%)"], ascending=[True, False])
        time_suffix = datetime.now().strftime("%H%M") if is_intraday else "收盘"
        file_name = f"精准短线选股_{target_date}_{time_suffix}.xlsx"
        df_res.to_excel(file_name, index=False)
        print(f"扫描完成！共选出 {len(df_res)} 只高度契合交易模型的股票，已保存至: {file_name}")
        print(df_res.to_string(index=False))
    else:
        print(f"扫描完成（日期 {target_date}），暂无完全符合严苛买点条件的标的。")


if __name__ == "__main__":
    run_scanner()