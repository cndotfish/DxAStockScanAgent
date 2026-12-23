# -*- coding: utf-8 -*-
"""模型二下一步对照实验：市场环境过滤 + 次日开盘买入。"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from types import SimpleNamespace
import backtest_engine as be

X141=pd.read_excel("backtest_outputs/回测明细_模型2_SL3_TP7_持有20_20231222_20261222.xlsx")
X37=pd.read_excel("backtest_outputs/回测明细_模型2_SL3_TP7_持有20_amp10_20231222_20261222.xlsx")
for X in (X141,X37):
    X["代码"]=X["代码"].astype(str).str.zfill(6); X["信号日"]=pd.to_datetime(X["信号日"])

# 1) 市场环境（全市场等权指数 + 宽度）
sds=[]
for s in be.list_cached_symbols():
    df=be.load_history(s)
    if df is not None and len(df)>=60:
        sds.append(SimpleNamespace(symbol=s, df=df, dates_arr=df["date"].values.astype("datetime64[ns]")))
print("loaded",len(sds),flush=True)
cal=be.build_calendar(sds)
reg60=be.build_market_regime(sds, cal, ma_period=60)
reg20=be.build_market_regime(sds, cal, ma_period=20)
pos={ts:i for i,ts in enumerate(cal)}

def eval_trades(X, allow_mask_dates, label):
    # allow_mask_dates: set of dates allowed
    m=X["信号日"].isin(allow_mask_dates)
    if m.sum()==0: print(f"{label:45s} n=0"); return
    r=X.loc[m,"收益"]
    print(f"{label:45s} n={len(r):3d} win={(r>0).mean()*100:5.1f}% avg={r.mean()*100:6.2f}% med={r.median()*100:6.2f}% sum={r.sum()*100:6.1f}%")
    return m

def mask_from(signal, ma_period=60, breadth_min=0.0, require_ma=True):
    reg=reg60 if ma_period==60 else reg20
    dates=set()
    for ts in cal:
        i=pos[ts]
        ok=(reg["close"][i]>reg["ma"][i]) if require_ma else True
        ok = ok and (reg["breadth"][i]>breadth_min)
        if ok: dates.add(ts)
    return dates

print("\n=== 市场环境过滤（作用于141笔全样本）===")
for label,kw in [
    ("MA60上方", dict(ma_period=60,require_ma=True,breadth_min=0.0)),
    ("MA60上方+宽度>0.4", dict(ma_period=60,require_ma=True,breadth_min=0.4)),
    ("MA60上方+宽度>0.5", dict(ma_period=60,require_ma=True,breadth_min=0.5)),
    ("MA60上方+宽度>0.6", dict(ma_period=60,require_ma=True,breadth_min=0.6)),
    ("MA20上方", dict(ma_period=20,require_ma=True,breadth_min=0.0)),
    ("MA20上方+宽度>0.4", dict(ma_period=20,require_ma=True,breadth_min=0.4)),
    ("MA20上方+宽度>0.5", dict(ma_period=20,require_ma=True,breadth_min=0.5)),
    ("宽度>0.5", dict(ma_period=60,require_ma=False,breadth_min=0.5)),
    ("宽度>0.4", dict(ma_period=60,require_ma=False,breadth_min=0.4)),
]:
    ds=mask_from(None,**kw)
    eval_trades(X141, ds, label+" [141]")
    eval_trades(X37, ds, label+" [37]")
print("\n=== 分年度：MA60上方+宽度>0.5（141笔）===")
ds=mask_from(None,ma_period=60,require_ma=True,breadth_min=0.5)
X=X141.copy(); X["年"]=X["信号日"].dt.year
for y,g in X.groupby("年"):
    m=g["信号日"].isin(ds); r=g.loc[m,"收益"]
    print(y,"原",len(g),f"{(g['收益']>0).mean()*100:.1f}% {g['收益'].mean()*100:.2f}%","过滤后",len(r), f"{(r>0).mean()*100 if len(r) else 0:.1f}% {r.mean()*100 if len(r) else 0:.2f}%")

# 2) 次日开盘买入对照（原 TP7/SL3/obs3/hold20 出场）
cache={}
def get(code):
    if code not in cache:
        d=be.load_history(code); d["date"]=pd.to_datetime(d["date"]); cache[code]=d
    return cache[code]

def sim_next_open(code, D, sl=3.0, tp=7.0, obs=3, max_hold=20):
    d=get(code); i=d.index[d["date"]==D][0]; n=len(d)
    entry_pos=i+1
    if entry_pos>=n: return None
    entry=float(d["open"].iloc[entry_pos])
    scan_start=entry_pos+1  # T+1，次日才能卖
    scan_end=min(entry_pos+max_hold,n-1)
    cl=d["close"].to_numpy(float); hi=d["high"].to_numpy(float); op=d["open"].to_numpy(float)
    slpx=entry*(1-sl/100); tppx=entry*(1+tp/100)
    ever=False; max_profit=0.0
    for p in range(scan_start,scan_end+1):
        c=cl[p]; h=hi[p]; o=op[p]
        max_profit=max(max_profit,h/entry-1)
        if h>entry: ever=True
        if c<=slpx: return dict(收益=c/entry-1, 出场类型="止损", 持有天数=p-entry_pos, 最高浮盈=max_profit, 入场价=round(entry,2), 入场日=d["date"].iloc[entry_pos])
        if h>=tppx: return dict(收益=max(o,tppx)/entry-1, 出场类型="止盈", 持有天数=p-entry_pos, 最高浮盈=max_profit, 入场价=round(entry,2), 入场日=d["date"].iloc[entry_pos])
        if (p-entry_pos)>=obs and not ever:
            return dict(收益=c/entry-1, 出场类型="时间(3天无浮盈)", 持有天数=p-entry_pos, 最高浮盈=max_profit, 入场价=round(entry,2), 入场日=d["date"].iloc[entry_pos])
    if entry_pos+max_hold>=n: return None
    p=entry_pos+max_hold
    return dict(收益=float(d["close"].iloc[p])/entry-1, 出场类型="时间(20天上限)", 持有天数=max_hold, 最高浮盈=max_profit, 入场价=round(entry,2), 入场日=d["date"].iloc[entry_pos])

print("\n=== 次日开盘买入对照（原出场规则）===")
for name,XX in [("141笔",X141),("37笔amp10",X37)]:
    rows=[]
    for _,r in XX.iterrows():
        t=sim_next_open(r["代码"],r["信号日"])
        if t: rows.append(t)
    D=pd.DataFrame(rows)
    if len(D)==0: continue
    print(f"-- {name} n={len(D)}")
    for lab,col in [("收盘买(原)","收益")]:
        pass
    # compare original for matched rows
    print(f"   原收盘买: win={(XX['收益']>0).mean()*100:.1f}% avg={XX['收益'].mean()*100:.2f}% med={XX['收益'].median()*100:.2f}%")
    rr=D["收益"]
    print(f"   次日开盘: win={(rr>0).mean()*100:.1f}% avg={rr.mean()*100:.2f}% med={rr.median()*100:.2f}% hold={D['持有天数'].mean():.1f}")
    D.to_excel(f"backtest_outputs/次日开盘对照_模型2_{name}.xlsx",index=False)
    # yearly
    D["年"]=pd.to_datetime(XX.loc[D.index,"信号日"]).dt.year if len(D)==len(XX) else None
