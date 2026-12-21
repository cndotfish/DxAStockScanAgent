import pandas as pd
from datetime import datetime, timedelta
import a_stock_scanner as scanner
from stock_patterns import check_core_buy_signal
import os

SYMBOL = "603733"
NAME = "仙鹤股份"
TARGET_DATE = "20250703"
CLOSED_END = "20250703"

scanner.ensure_cache_dir()


p = os.path.join("kline_cache", "603733.pkl")
print("缓存文件存在:", os.path.exists(p))
if os.path.exists(p):
    df = pd.read_pickle(p)
    print("缓存行数:", len(df))
    print("缓存列:", list(df.columns))
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        print("日期范围:", df["date"].min().date(), "~", df["date"].max().date())
        print("包含 2025-07-03:", df["date"].min() <= pd.Timestamp("2025-07-03") <= df["date"].max())
        print("<=2025-07-03 的行数:", (df["date"] <= "2025-07-03").sum())

# 1. 取数（回测模式，截断到 2025-07-03）
df_d, df_w, df_m, did_req = scanner.fetch_qfq_daily_with_cache(
    symbol=SYMBOL,
    closed_end_date_str=CLOSED_END,
    target_date_str=TARGET_DATE,
    is_intraday=False,
    spot_data=None,
    is_backtest=True,
)
print(f"did_request={did_req}")
if df_d is None:
    print("df_d 为空！可能原因：缓存缺失且拉取失败，或数据不足60根")
    raise SystemExit

print(f"日线根数={len(df_d)}, 范围 {df_d['date'].min().date()} ~ {df_d['date'].max().date()}")
print(f"周线根数={len(df_w)}, 月线根数={len(df_m)}")

# 2. 打印买点日附近日线
print("\n=== 2025-06-24 ~ 2025-07-03 日线 ===")
cols = ["date","open","close","high","low","amount","pct_chg","MA5","MA10","MA20","DIF","DEA","MACD","K","D","J"]
show = df_d[(df_d["date"] >= "2025-06-24") & (df_d["date"] <= "2025-07-03")]
print(show[cols].to_string(index=False))

# 3. 逐条件诊断模型四
print("\n=== 模型四逐条件诊断 ===")
df = df_d.iloc[-40:].reset_index(drop=True)
if len(df) < 25:
    print(f"日线不足25根: {len(df)}")
    raise SystemExit

t0, t1, t2 = df.iloc[-1], df.iloc[-2], df.iloc[-3]
print(f"t0 日期={t0['date'].date()}, 收盘={t0['close']}")

# 条件1：月线上升趋势
if len(df_m) < 12:
    print(f"[1] 月线不足12根: {len(df_m)} -> FAIL")
else:
    m_now = df_m.iloc[-1]["close"]
    m_12ago = df_m.iloc[-12]["close"]
    print(f"[1] 月线上升: now={m_now:.2f}, 12月前={m_12ago:.2f}, 比值={m_now/m_12ago:.3f} (需>1.02) -> {'PASS' if m_now>m_12ago*1.02 else 'FAIL'}")

# 条件2：日线回调 8%-20%
recent_high = df.iloc[-20:-1]["high"].max()
drawdown = (recent_high - t0["close"]) / recent_high
print(f"[2] 回调幅度: 20日高点={recent_high:.2f}, t0收盘={t0['close']:.2f}, 回撤={drawdown:.2%} (需8%-20%) -> {'PASS' if 0.08<=drawdown<=0.20 else 'FAIL'}")

# 条件3：均线收敛
ma_spread_1 = abs(t0["MA5"] - t0["MA10"]) / t0["MA10"]
ma_spread_2 = abs(t0["MA10"] - t0["MA20"]) / t0["MA20"]
ma20_5ago = df.iloc[-6]["MA20"]
print(f"[3] 均线收敛: |MA5-MA10|/MA10={ma_spread_1:.2%}, |MA10-MA20|/MA20={ma_spread_2:.2%} (需<2%) -> {'PASS' if ma_spread_1<=0.02 and ma_spread_2<=0.02 else 'FAIL'}")
print(f"    MA20走平: t0={t0['MA20']:.3f}, 5日前={ma20_5ago:.3f}, 比值={t0['MA20']/ma20_5ago:.4f} (需>=0.99) -> {'PASS' if t0['MA20']>=ma20_5ago*0.99 else 'FAIL'}")

# 条件4：点火阳线（t-3 或 t-4）
ignition = None
ignition_idx = None
for offset in [3, 4]:
    cand = df.iloc[-offset]
    vol_ma5_before = df.iloc[-offset-5:-offset]["amount"].mean()
    ok_pct = cand["pct_chg"] >= 2.0
    ok_vol = cand["amount"] >= vol_ma5_before * 1.3
    ok_ma = cand["close"] > cand["MA5"]
    print(f"[4] 候选点火日 offset=-{offset} 日期={cand['date'].date()}: pct={cand['pct_chg']:.2f}% (需>=2) {ok_pct}, 量={cand['amount']:.0f} vs 前5均量*1.3={vol_ma5_before*1.3:.0f} {ok_vol}, 收>MA5={cand['close']:.2f}>{cand['MA5']:.2f} {ok_ma}")
    if ok_pct and ok_vol and ok_ma:
        ignition = cand
        ignition_idx = len(df) - offset
        break
print(f"[4] 点火日: {'找到 ' + str(ignition['date'].date()) if ignition is not None else '未找到 -> FAIL'}")

# 条件5：点火后缩量回调
if ignition is not None:
    post = df.iloc[ignition_idx+1:]
    print(f"[5] 点火后交易日数={len(post)} (需2-4)")
    for _, day in post.iterrows():
        ratio = day["amount"] / ignition["amount"]
        print(f"    {day['date'].date()}: amount={day['amount']:.0f}, 点火量比={ratio:.2%} (需<85%) -> {'PASS' if ratio<0.85 else 'FAIL'}")

# 条件6：t0 企稳
print(f"[6] t0 pct_chg={t0['pct_chg']:.2f}% (需-1.5~1.0) -> {'PASS' if -1.5<=t0['pct_chg']<=1.0 else 'FAIL'}")
if ignition is not None:
    print(f"    t0收盘={t0['close']:.2f} vs 点火日开盘={ignition['open']:.2f} (需>=) -> {'PASS' if t0['close']>=ignition['open'] else 'FAIL'}")
    prev_low = df.iloc[ignition_idx-1]["low"]
    print(f"    t0低点={t0['low']:.2f} vs 点火前低={prev_low:.2f} (需>) -> {'PASS' if t0['low']>prev_low else 'FAIL'}")
print(f"    t0收盘={t0['close']:.2f} vs MA5*0.995={t0['MA5']*0.995:.2f} (需>=) -> {'PASS' if t0['close']>=t0['MA5']*0.995 else 'FAIL'}")

# 4. 总入口结果
pattern, info = check_core_buy_signal(df_d, df_w, df_m)
print(f"\n=== check_core_buy_signal 结果: pattern={pattern}, info={info} ===")