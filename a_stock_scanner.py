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
AS_OF_DATE = None                # 设为 None 为正常模式；回测指定日期填 "YYYYMMDD"，如 "20260721"
RUN_MODE = "auto"                # 运行模式: "auto"(自动识别) | "intraday"(强制盘中) | "post"(强制盘后)
REQUEST_SLEEP = 0.20             # 接口请求间隔（秒）
TEST_LIMIT = None                # 设为 None 扫描全市场（如需调试可改为 100）
CACHE_DIR = "kline_cache"        # 本地日线缓存目录
BACKTEST_OUT_DIR = "backtest_outputs"  # 回测结果独立导出目录
HISTORY_DAYS = 550               # 历史数据保留/首次拉取天数（约1.5年）
INCREMENTAL_OVERLAP_DAYS = 10    # 增量更新回溯重叠天数（用于校验前复权除权除息变化）
# ====================================================


def ensure_cache_dir():
    os.makedirs(CACHE_DIR, exist_ok=True)


def ensure_backtest_dir():
    os.makedirs(BACKTEST_OUT_DIR, exist_ok=True)


def normalize_as_of_date(as_of_date):
    """校验并标准化回测日期为 YYYYMMDD 字符串"""
    if as_of_date is None or str(as_of_date).strip() == "":
        return None
    raw = str(as_of_date).strip()
    dt = pd.to_datetime(raw, format="%Y%m%d", errors="raise")
    return dt.strftime("%Y%m%d")


def get_market_status(as_of_date=None, run_mode="auto"):
    """
    自动识别或手动指定市场运行模式：
    - run_mode="intraday"：强制盘中模式，用实时快照拼接当日K线（需在交易日使用）
    - run_mode="post"：强制盘后模式，只使用已收盘数据
    - run_mode="auto"：按当前时间自动识别（原逻辑）
    - 若指定 AS_OF_DATE：强制回测模式，优先级高于 run_mode
    """
    fixed_date = normalize_as_of_date(as_of_date)
    if fixed_date is not None:
        print(f"【回测模式】指定回测截止日期: {fixed_date}（强制按收盘后截断，禁用盘中快照与未来数据）")
        return fixed_date, fixed_date, False

    now = datetime.now()
    today_str = now.strftime("%Y%m%d")

    # 获取交易日历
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

    # 手动强制模式优先
    mode = str(run_mode).strip().lower()
    if mode == "intraday":
        # 手动盘中模式：日历中最后一个交易日就是上一收盘日（因为今天不在日历里）
        prev_close_day = latest_trade_day
        print(f"【手动盘中模式】当前时间 {now.strftime('%H:%M')}，历史缓存对齐至上一收盘日({prev_close_day})，今日({today_str})采用实时快照动态拼接。")
        return prev_close_day, today_str, True

    if mode == "post":
        print(f"【手动盘后模式】目标已收盘交易日: {latest_trade_day}")
        return latest_trade_day, latest_trade_day, False

    # auto 模式：原逻辑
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
    盘中一次性拉取全市场A股实时行情快照，构建 {股票代码: 当日OHLCV字典} 映射。
    优先使用新浪接口，避免东方财富分页限流导致只返回100条的问题。
    """
    print("正在拉取全市场实时行情快照（新浪接口，用于尾盘动态合成当日K线）...")
    try:
        df_spot = ak.stock_zh_a_spot_sina()
        if df_spot is None or df_spot.empty:
            print("新浪快照返回空数据。")
            return {}

        spot_map = {}
        for _, row in df_spot.iterrows():
            code = str(row.get("代码", "")).strip()
            # 新浪代码带市场前缀，如 sh600000 / sz000001，剥离为纯6位代码
            if code.startswith(("sh", "sz", "bj")):
                code = code[2:]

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
        print(f"新浪实时快照拉取异常({e})，将回退至单只增量请求模式。")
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


def fetch_qfq_daily_with_cache(
    symbol,
    closed_end_date_str,
    target_date_str,
    is_intraday,
    spot_data=None,
    is_backtest=False,
):
    """
    带本地缓存、盘后增量更新与盘中实时拼接的日线获取函数。
    回测模式（is_backtest=True）下严格截断 date <= target_date_str，防止未来数据泄露。
    """
    cache_path = os.path.join(CACHE_DIR, f"{symbol}.pkl")
    start_full_str = (datetime.strptime(closed_end_date_str, "%Y%m%d") - timedelta(days=HISTORY_DAYS)).strftime("%Y%m%d")
    did_request = False

    df_d = None
    if os.path.exists(cache_path):
        try:
            df_cached = pd.read_pickle(cache_path)
            if df_cached is not None and not df_cached.empty:
                df_cached["date"] = pd.to_datetime(df_cached["date"])
                last_cached_dt = df_cached["date"].max()
                last_cached_str = last_cached_dt.strftime("%Y%m%d")

                if is_backtest:
                    if last_cached_str >= closed_end_date_str:
                        df_d = df_cached[df_cached["date"] <= pd.to_datetime(closed_end_date_str)].copy()
                    else:
                        inc_start_str = (last_cached_dt - timedelta(days=INCREMENTAL_OVERLAP_DAYS)).strftime("%Y%m%d")
                        df_inc = _fetch_raw_qfq(symbol, inc_start_str, closed_end_date_str)
                        did_request = True
                        if df_inc is not None and not df_inc.empty:
                            df_merged = (
                                pd.concat([df_cached, df_inc], ignore_index=True)
                                .sort_values("date")
                                .drop_duplicates(subset=["date"], keep="last")
                            )
                            df_d = df_merged[df_merged["date"] <= pd.to_datetime(closed_end_date_str)].copy()
                        else:
                            df_d = df_cached[df_cached["date"] <= pd.to_datetime(closed_end_date_str)].copy()
                else:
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

    if df_d is None or df_d.empty:
        return None, None, None, did_request

    df_d["date"] = pd.to_datetime(df_d["date"])
    if is_backtest:
        df_d = df_d[df_d["date"] <= pd.to_datetime(closed_end_date_str)].copy().reset_index(drop=True)

    if len(df_d) < 60:
        return None, None, None, did_request

    if did_request and not is_backtest:
        base_cols = [c for c in ["date", "open", "close", "high", "low", "volume", "amount"] if c in df_d.columns]
        df_d[base_cols].to_pickle(cache_path)

    df_work = df_d.copy()

    if is_intraday and not is_backtest:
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
    """
    模型一/模型二大周期底部确认条件（月线分位<=40% + 近3月振幅<=30% + 月线近2月不破前第3月低 + 周线近2周不破前4周低）：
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


def check_core_buy_signal(df_d, df_w, df_m):
    """
    核心买点模型（三大实战模型并联，各自在模型内部包含大周期月/周线条件）：
- 模型一：单阳点火_次日缩量低吸（TCL/小商品城型 - 趋势启动初段 + 大周期共振）
- 模型二：倍量大阳_两日缩量回踩（森麒麟型 - 强势突破洗盘 + 大周期共振）
- 模型三：超跌底部_放量首站MA5（云图控股型 - 月线分位<=40% + 日线超跌首站MA5）
    """
    df = df_d.iloc[-40:].reset_index(drop=True)
    if len(df) < 25:
        return None, ""

    t0 = df.iloc[-1]  # 今天（买点日）
    t1 = df.iloc[-2]  # 昨天
    t2 = df.iloc[-3]  # 前天
    recent_low = df.iloc[-20:-2]["low"].min()

    # =========================================================================
    # 模型 1：单阳点火_次日缩量低吸（大周期共振 + 趋势均线/MACD + 昨日点火今日缩量回踩）
    # =========================================================================
    htf1_ok, htf1_info = check_monthly_and_weekly(df_w, df_m)
    vol_ma5_t1 = df.iloc[-7:-2]["amount"].mean()
    m1_cond = (
        htf1_ok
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
    if m1_cond:
        return "单阳点火_次日缩量低吸(TCL/小商品城型)", htf1_info

    # =========================================================================
    # 模型 2：倍量大阳_两日缩量回踩（大周期共振 + 趋势均线/MACD + 前天倍量阳线两日缩量）
    # =========================================================================
    htf2_ok, htf2_info = check_monthly_and_weekly(df_w, df_m)
    vol_ma5_t2 = df.iloc[-8:-3]["amount"].mean()
    m2_cond = (
        htf2_ok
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
    if m2_cond:
        return "倍量大阳_两日缩量回踩(森麒麟型)", htf2_info

    # =========================================================================
    # 模型 3：超跌底部_放量首站MA5（月线分位<=40% + 深水超跌 + 放量首站MA5 + MACD/KDJ）
    # =========================================================================
    htf3_ok, htf3_info = check_model3_htf(df_w, df_m)
    vol_ma5_t0 = df.iloc[-6:-1]["amount"].mean()
    m3_cond = (
        htf3_ok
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
    if m3_cond:
        return "超跌底部_放量首站MA5(云图控股型)", htf3_info

    return None, ""


def build_output_filepath(target_date, is_intraday, is_backtest):
    """生成常规或回测独立导出文件路径"""
    if is_backtest:
        ensure_backtest_dir()
        return os.path.join(BACKTEST_OUT_DIR, f"回测选股_{target_date}_收盘.xlsx")
    time_suffix = datetime.now().strftime("%H%M") if is_intraday else "收盘"
    return f"精准短线选股_{target_date}_{time_suffix}.xlsx"


def run_scanner(as_of_date=AS_OF_DATE, run_mode=RUN_MODE):
    ensure_cache_dir()
    is_backtest = normalize_as_of_date(as_of_date) is not None
    closed_end_date, target_date, is_intraday = get_market_status(
        as_of_date=as_of_date, run_mode=run_mode
    )

    spot_map = {}
    if is_intraday and not is_backtest:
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

    if is_backtest:
        mode_tag = "历史回测"
    else:
        mode_tag = "尾盘实时" if is_intraday else "盘后收盘"

    print(f"开始执行【{mode_tag}】精准共振买点扫描（基准/买点日期: {target_date}，缓存目录: ./{CACHE_DIR}/）...")

    for _, row in tqdm(pool.iterrows(), total=len(pool)):
        symbol = row["代码"]
        name = row["名称"]

        try:
            spot_data = spot_map.get(symbol) if (is_intraday and not is_backtest) else None
            if is_intraday and not is_backtest and spot_data is None:
                continue

            df_d, df_w, df_m, did_request = fetch_qfq_daily_with_cache(
                symbol=symbol,
                closed_end_date_str=closed_end_date,
                target_date_str=target_date,
                is_intraday=is_intraday and not is_backtest,
                spot_data=spot_data,
                is_backtest=is_backtest,
            )
            if did_request:
                net_req_count += 1
                time.sleep(REQUEST_SLEEP)
            else:
                cache_hit_count += 1

            if df_d is None:
                continue

            pattern_name, htf_info = check_core_buy_signal(df_d, df_w, df_m)
            if not pattern_name:
                continue

            latest = df_d.iloc[-1]
            candidates.append({
                "代码": symbol,
                "名称": name,
                "最新价": round(latest["close"], 2),
                "今日涨跌幅(%)": round(latest["pct_chg"], 2),
                "匹配买点模型": pattern_name,
                "大周期位置": htf_info,
                "MACD_DIF": round(latest["DIF"], 3),
                "KDJ_J值": round(latest["J"], 1),
            })
        except Exception:
            continue

    print(f"数据统计：命中纯本地缓存 {cache_hit_count} 只，发起增量/全量网络请求 {net_req_count} 只。")

    if candidates:
        df_res = pd.DataFrame(candidates)
        df_res = df_res.sort_values(by=["匹配买点模型", "今日涨跌幅(%)"], ascending=[True, False])
        file_name = build_output_filepath(target_date, is_intraday, is_backtest)
        try:
            df_res.to_excel(file_name, index=False)
        except PermissionError:
            base, ext = os.path.splitext(file_name)
            file_name = f"{base}_{datetime.now().strftime('%H%M%S')}{ext}"
            df_res.to_excel(file_name, index=False)
        print(f"扫描完成！共选出 {len(df_res)} 只高度契合交易模型的股票，已保存至: {file_name}")
        print(df_res.to_string(index=False))
    else:
        print(f"扫描完成（日期 {target_date}），暂无完全符合买点模型条件的标的。")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="A股精准共振买点扫描器")
    parser.add_argument("--mode", choices=["auto", "intraday", "post"], default=RUN_MODE,
                        help="运行模式：auto=自动识别，intraday=强制盘中，post=强制盘后")
    parser.add_argument("--date", default=AS_OF_DATE,
                        help="回测截止日期 YYYYMMDD，优先级高于 mode")
    args = parser.parse_args()
    run_scanner(as_of_date=args.date, run_mode=args.mode)