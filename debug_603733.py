import pandas as pd
from datetime import datetime, timedelta
import a_stock_scanner as scanner
from stock_patterns import (
    check_core_buy_signal,
    check_model4_htf,
    calc_htf_indicators,
)
import os


NAME = "仙鹤股份"
SYMBOL = "603733"   # 仙鹤股份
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

# 补充计算 MA60/MA120/MA180（如果 calc_indicators 还没加）
for w in [60, 120, 180]:
    col = f"MA{w}"
    if col not in df_d.columns:
        df_d[col] = df_d["close"].rolling(w).mean()

# 2. 打印 6/18 ~ 7/3 日线（含 6/23 单针探底）
print("\n=== 2025-06-18 ~ 2025-07-03 日线 ===")
cols = ["date","open","close","high","low","amount","pct_chg",
        "MA5","MA10","MA20","MA60","MA120","MA180",
        "DIF","DEA","MACD","K","D","J"]
show = df_d[(df_d["date"] >= "2025-06-18") & (df_d["date"] <= "2025-07-03")]
print(show[cols].to_string(index=False))

# 3. 逐条件诊断模型四（窗口 90 日）
print("\n=== 模型四逐条件诊断（90日窗口） ===")
df = df_d.iloc[-90:].reset_index(drop=True)
if len(df) < 60:
    print(f"日线不足60根: {len(df)}")
    raise SystemExit

t0, t1, t2 = df.iloc[-1], df.iloc[-2], df.iloc[-3]
print(f"t0 日期={t0['date'].date()}, 收盘={t0['close']}")

# 条件1：新大周期规则（月线趋势/动能 + 周线趋势/回调确认）
mw = calc_htf_indicators(df_m)
ww = calc_htf_indicators(df_w)
print("\n=== 月线指标（近6根）===")
mcols = ["date", "close", "MA5", "MA10", "MA20", "DIF", "DEA", "MACD"]
print(mw.tail(6)[mcols].round(3).to_string(index=False))
print("\n=== 周线指标（近6根）===")
wcols = ["date", "close", "MA5", "MA10", "MA20", "MA30", "MA60",
         "DIF", "DEA", "MACD", "K", "D"]
print(ww.tail(6)[wcols].round(3).to_string(index=False))
htf_ok, htf_info = check_model4_htf(df_w, df_m)
print(f"\n[1] 模型四大周期条件 -> {'PASS' if htf_ok else 'FAIL'}  {htf_info}")

# 条件2：近90日高点回撤 8%-25%
lookback = df.iloc[-90:-1] if len(df) >= 90 else df.iloc[:-1]
recent_high = lookback["high"].max()
recent_high_date = lookback.loc[lookback["high"].idxmax(), "date"]
drawdown = (recent_high - t0["close"]) / recent_high
print(f"[2] 回调幅度: 90日高点={recent_high:.2f}({recent_high_date.date()}), t0收盘={t0['close']:.2f}, 回撤={drawdown:.2%} (需8%-25%) -> {'PASS' if 0.08<=drawdown<=0.25 else 'FAIL'}")

# 条件2.5：单针探底
# 在窗口最低价 2% 以内的候选 K 线中，从后往前找满足"阳线 + 下影>=实体*1.5"的
window_low = lookback["low"].min()
candidates = lookback[lookback["low"] <= window_low * 1.02].copy()
candidates["lower_shadow"] = candidates.apply(
    lambda r: min(r["open"], r["close"]) - r["low"], axis=1
)
candidates["body"] = candidates.apply(
    lambda r: abs(r["close"] - r["open"]), axis=1
)
candidates["is_yang"] = candidates["close"] > candidates["open"]
candidates["shadow_ok"] = (candidates["body"] > 0) & (candidates["lower_shadow"] >= candidates["body"] * 1.5)
candidates["valid"] = candidates["is_yang"] & candidates["shadow_ok"]

print(f"[2.5] 窗口最低价={window_low:.2f}, 2%以内候选数={len(candidates)}")
for _, r in candidates.iterrows():
    ratio = r["lower_shadow"] / r["body"] if r["body"] > 0 else float("inf")
    print(f"    候选 {r['date'].date()}: low={r['low']:.2f}, open={r['open']:.2f}, close={r['close']:.2f}, 阳线={r['is_yang']}, 下影={r['lower_shadow']:.2f}, 实体={r['body']:.2f}, 影/体={ratio:.2f}, 有效={r['valid']}")

valid_probes = candidates[candidates["valid"]].sort_values("date", ascending=False)
if valid_probes.empty:
    print(f"[2.5] 单针探底 -> FAIL（2%以内无有效单针探底阳线）")
    probe = None
else:
    probe = valid_probes.iloc[0]  # 取最近的一根有效单针探底
    probe_date = probe["date"].date()
    ratio = probe["lower_shadow"] / probe["body"] if probe["body"] > 0 else float("inf")
    print(f"[2.5] 单针探底: 选中={probe_date}, low={probe['low']:.2f}, open={probe['open']:.2f}, close={probe['close']:.2f}, 阳线={probe['is_yang']}, 下影={probe['lower_shadow']:.2f}, 实体={probe['body']:.2f}, 影/体={ratio:.2f} (需>=1.5) -> PASS")
    ma180_at_probe = probe.get("MA180", None)
    if ma180_at_probe is not None and pd.notna(ma180_at_probe):
        ma180_ok = probe["low"] >= ma180_at_probe * 0.90
        print(f"      距MA180: 探底low={probe['low']:.2f}, MA180={ma180_at_probe:.2f}, low/MA180={probe['low']/ma180_at_probe:.3f} (需>=0.90) -> {'PASS' if ma180_ok else 'FAIL'}")
    else:
        print(f"      MA180 不可用（探底日MA180为NaN）")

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

# 4. 总入口结果（当前 stock_patterns 还是旧版，这里仅作参考）
try:
    pattern, info = check_core_buy_signal(df_d, df_w, df_m)
    print(f"\n=== check_core_buy_signal 结果: pattern={pattern}, info={info} ===")
except TypeError as e:
    print(f"\n=== check_core_buy_signal 调用签名不匹配（旧版未改）: {e} ===")