import time
import warnings
from datetime import datetime, timedelta
import akshare as ak
import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ==================== 参数配置区 ====================
BIG_ORDER_THRESHOLD = 500 * 1e4  # 大单金额阈值：500万元
REQUEST_SLEEP = 0.25  # 接口请求间隔（秒）
TEST_LIMIT = None  # 已验证跑通，设为 None 扫描全市场（如需调试可改为 100）
# ====================================================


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


def fetch_qfq_daily_and_resample(symbol, start_date_10y, end_date):
    """拉取前复权日线并本地合成周线、月线"""
    tx_symbol = add_prefix(symbol)
    df_d = ak.stock_zh_a_hist_tx(
        symbol=tx_symbol,
        start_date=start_date_10y,
        end_date=end_date,
        adjust="qfq",
    )
    if df_d is None or len(df_d) < 60:
        return None, None, None

    df_d["date"] = pd.to_datetime(df_d["date"])
    df_d = df_d.sort_values("date").reset_index(drop=True)
    df_d["pct_chg"] = df_d["close"].pct_change() * 100
    df_d = calc_indicators(df_d)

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
    return df_d, df_w, df_m


def check_monthly_and_weekly(df_w, df_m):
    """大周期过滤：月线底部止跌 + 周线企稳"""
    if len(df_m) < 6 or len(df_w) < 8:
        return False, ""

    # 1. 月线处于近12个月最高最低区间的 40% 分位以下（确保在相对底部）
    lookback_m = df_m.iloc[-12:] if len(df_m) >= 12 else df_m
    m_high, m_low = lookback_m["high"].max(), lookback_m["low"].min()
    if m_high == m_low:
        return False, ""
    pos_ratio = (df_m.iloc[-1]["close"] - m_low) / (m_high - m_low)
    if pos_ratio > 0.40:
        return False, ""

    # 2. 月线止跌：最近2个月最低价不跌破 T-2月最低价，且近3个月收盘振幅 <= 30%
    m_t0, m_t1, m_t2 = df_m.iloc[-1], df_m.iloc[-2], df_m.iloc[-3]
    recent_3m_closes = df_m.iloc[-3:]["close"]
    m_amp = (recent_3m_closes.max() - recent_3m_closes.min()) / recent_3m_closes.min()
    if m_amp > 0.30 or min(m_t0["low"], m_t1["low"]) < m_t2["low"]:
        return False, ""

    # 3. 周线企稳：最近2周最低价不跌破前4周最低点
    if df_w.iloc[-2:]["low"].min() < df_w.iloc[-6:-2]["low"].min():
        return False, ""

    return True, f"月线分位:{pos_ratio:.1%}, 近3月振幅:{m_amp:.1%}"


def check_core_buy_signal(df_d):
    """
    核心买点模型（融合 TCL科技、森麒麟、小商品城 三大案例的共同基因）：
    1. 均线多头支撑：收盘价 >= MA5，且 MA5 > MA20
    2. 底部MACD动能向上：MACD红柱 > 0，DIF处于底部区域(<0.1)且持续向上
    3. 点火+缩量回踩结构：
       - 模式1（T-1日点火，T日缩量回踩/整固，如TCL科技、小商品城）
       - 模式2（T-2日点火，T-1和T日连续2日缩量回踩，如森麒麟）
    """
    df = df_d.iloc[-40:].reset_index(drop=True)
    if len(df) < 25:
        return None

    t0 = df.iloc[-1]  # 今天（买点日）
    t1 = df.iloc[-2]  # 昨天
    t2 = df.iloc[-3]  # 前天
    recent_low = df.iloc[-20:-2]["low"].min()

    # --- 硬条件1：均线多头托底，买点当天守住 5日线 ---
    if not (t0["close"] >= t0["MA5"] * 0.995 and t0["MA5"] > t0["MA20"]):
        return None

    # --- 硬条件2：MACD 处于底部金叉上升通道 ---
    if not (t0["MACD"] > 0 and t0["DIF"] < 0.15 and t0["DIF"] > t1["DIF"]):
        return None

    # --- 硬条件3：今日（买点日）必须是缩量蓄势，不能追大阳线 ---
    if not (-3.2 <= t0["pct_chg"] <= 1.5):
        return None

    # --- 模式 1：昨天(T-1)放量阳线点火，今天(T0)缩量整固/单阴回踩（TCL科技 & 小商品城型） ---
    vol_ma5_t1 = df.iloc[-7:-2]["amount"].mean()
    m1_fire = (t1["pct_chg"] >= 2.2) and (t1["amount"] >= vol_ma5_t1 * 1.45)
    m1_pullback = (t0["amount"] < t1["amount"] * 0.95) and (t0["close"] >= (t1["open"] + t1["close"]) / 2)
    m1_bottom = t0["low"] > recent_low

    if m1_fire and m1_pullback and m1_bottom:
        return "单阳点火_次日缩量低吸(TCL/小商品城型)"

    # --- 模式 2：前天(T-2)倍量大阳点火，昨天与今天连续2日缩量回踩（森麒麟型） ---
    vol_ma5_t2 = df.iloc[-8:-3]["amount"].mean()
    m2_fire = (t2["pct_chg"] >= 4.0) and (t2["amount"] >= vol_ma5_t2 * 1.7)
    m2_pb1 = (-3.0 <= t1["pct_chg"] <= 0.5) and (t1["amount"] < t2["amount"] * 0.70)
    m2_pb0 = (-3.0 <= t0["pct_chg"] <= 0.5) and (t0["amount"] < t1["amount"] * 0.95)
    m2_support = (t0["close"] >= (t2["open"] + t2["close"]) / 2) and (t0["low"] > recent_low)

    if m2_fire and m2_pb1 and m2_pb0 and m2_support:
        return "倍量大阳_两日缩量回踩(森麒麟型)"

    return None


def check_big_orders(symbol):
    """检测最新交易日盘口分笔成交中的 500万以上买卖大单"""
    try:
        tx_symbol = add_prefix(symbol)
        df_tick = ak.stock_zh_a_tick_tx_js(symbol=tx_symbol)
        if df_tick is None or df_tick.empty:
            return False, "无分笔数据"

        vol_col = "成交量" if "成交量" in df_tick.columns else "成交量(手)"
        price_col = "成交价格" if "成交价格" in df_tick.columns else "价格"
        type_col = "性质" if "性质" in df_tick.columns else "买卖盘性质"

        df_tick["成交额"] = df_tick[price_col] * df_tick[vol_col] * 100
        big_orders = df_tick[df_tick["成交额"] >= BIG_ORDER_THRESHOLD]
        if big_orders.empty:
            return False, "当日无500万+大单"

        buy_big = big_orders[big_orders[type_col].str.contains("买", na=False)]["成交额"].sum()
        sell_big = big_orders[big_orders[type_col].str.contains("卖", na=False)]["成交额"].sum()

        if buy_big >= BIG_ORDER_THRESHOLD and buy_big > sell_big * 2:
            return True, f"500万+大单买入:{buy_big/1e4:.0f}万 vs 卖出:{sell_big/1e4:.0f}万"
        return False, f"大单未占优(买:{buy_big/1e4:.0f}万/卖:{sell_big/1e4:.0f}万)"
    except Exception as e:
        return False, f"大单跳过({str(e)[:12]})"


def run_scanner():
    end_date = datetime.now().strftime("%Y%m%d")
    start_date_10y = (datetime.now() - timedelta(days=365 * 10)).strftime("%Y%m%d")

    pool = get_base_stock_pool()
    if TEST_LIMIT:
        pool = pool.head(TEST_LIMIT)
        print(f"【调试模式】仅扫描前 {TEST_LIMIT} 只股票...")

    candidates = []
    print("\n开始执行精准共振买点扫描（均线多头 + 底部MACD金叉 + 点火后缩量回踩）...")

    for _, row in tqdm(pool.iterrows(), total=len(pool)):
        symbol = row["代码"]
        name = row["名称"]

        try:
            df_d, df_w, df_m = fetch_qfq_daily_and_resample(symbol, start_date_10y, end_date)
            time.sleep(REQUEST_SLEEP)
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

            # 3. 500万大单检测
            big_ok, big_info = check_big_orders(symbol)
            time.sleep(REQUEST_SLEEP)

            latest = df_d.iloc[-1]
            candidates.append({
                "代码": symbol,
                "名称": name,
                "最新收盘价": round(latest["close"], 2),
                "今日涨跌幅(%)": round(latest["pct_chg"], 2),
                "匹配买点模型": pattern_name,
                "MACD_DIF": round(latest["DIF"], 3),
                "KDJ_J值": round(latest["J"], 1),
                "大周期位置": mw_info,
                "500万大单检测": big_info,
                "大单达标": "是" if big_ok else "待观察",
            })
        except Exception:
            continue

    if candidates:
        df_res = pd.DataFrame(candidates)
        df_res = df_res.sort_values(by=["大单达标", "匹配买点模型"], ascending=[True, True])
        file_name = f"精准短线选股_{end_date}.xlsx"
        df_res.to_excel(file_name, index=False)
        print(f"\n扫描完成！共选出 {len(df_res)} 只高度契合你交易模型的股票，已保存至: {file_name}")
        print(df_res.to_string(index=False))
    else:
        print("\n今日全市场扫描完成，暂无完全符合严苛买点条件的标的。")


if __name__ == "__main__":
    run_scanner()

