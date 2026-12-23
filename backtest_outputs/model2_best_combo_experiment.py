# -*- coding: utf-8 -*-
"""模型二最优组合对照：市场过滤 × 买入时点 × 出场模式。"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from types import SimpleNamespace
import backtest_engine as be

TP,SL,OBS,BASE_HOLD,TREND_HOLD,CLOSE_GAIN_MIN=7.0,3.0,3,20,40,4.0

X141=pd.read_excel("backtest_outputs/回测明细_模型2_SL3_TP7_持有20_20231222_20261222.xlsx")
X37=pd.read_excel("backtest_outputs/回测明细_模型2_SL3_TP7_持有20_amp10_20231222_20261222.xlsx")
for X in (X141,X37):
    X["代码"]=X["代码"].astype(str).str.zfill(6); X["信号日"]=pd.to_datetime(X["信号日"])

# ---- 加载数据 & 计算市场环境 ----
sds=[]; dfs={}
for s in be.list_cached_symbols():
    df=be.load_history(s)
    if df is not None and len(df)>=60:
        sds.append(SimpleNamespace(symbol=s,df=df,dates_arr=df["date"].values.astype("datetime64[ns]")))
        dfs[s]=df
print("loaded",len(sds),flush=True)
cal=be.build_calendar(sds)
reg=be.build_market_regime(sds,cal,ma_period=60)
reg_map={cal[i]:i for i in range(len(cal))}

def allow_dates(mode):
    allowed=set()
    for i,ts in enumerate(cal):
        if reg["close"][i]>reg["ma"][i]:
            if mode=="ma60": allowed.add(ts)
            elif mode=="ma60_b40" and reg["breadth"][i]>0.4: allowed.add(ts)
            elif mode=="ma60_b50" and reg["breadth"][i]>0.5: allowed.add(ts)
    return allowed
ALLOW={m:allow_dates(m) for m in ("ma60","ma60_b40","ma60_b50")}

# ---- 交易模拟 ----
def sim(code, D, entry_mode="close", exit_mode="baseline"):
    d=dfs[code]; i=int(np.searchsorted(d["date"].values.astype("datetime64[ns]"),np.datetime64(D),side="right"))-1
    n=len(d)
    if entry_mode=="close":
        entry_pos=i; entry=float(d["close"].iloc[i]); scan_start=i+1
    else:
        entry_pos=i+1
        if entry_pos+1>=n: return None
        entry=float(d["open"].iloc[entry_pos]); scan_start=entry_pos+1
    if scan_start>=n: return None
    hi=d["high"].to_numpy(float); lo=d["low"].to_numpy(float); op=d["open"].to_numpy(float); cl=d["close"].to_numpy(float); ma=d["MA5"].to_numpy(float)
    slpx=entry*(1-SL/100); tppx=entry*(1+TP/100)
    ever=False; max_profit=0.0
    if exit_mode=="baseline":
        end=min(entry_pos+BASE_HOLD,n-1)
        for p in range(scan_start,end+1):
            c,o,h=cl[p],op[p],hi[p]
            max_profit=max(max_profit,h/entry-1)
            if h>entry: ever=True
            if c<=slpx: return dict(收益=c/entry-1,出场类型="止损",持有天数=p-entry_pos,最高浮盈=max_profit,出场日=d["date"].iloc[p].date())
            if h>=tppx: return dict(收益=max(o,tppx)/entry-1,出场类型="止盈",持有天数=p-entry_pos,最高浮盈=max_profit,出场日=d["date"].iloc[p].date())
            if (p-entry_pos)>=OBS and not ever:
                return dict(收益=c/entry-1,出场类型="3天无浮盈",持有天数=p-entry_pos,最高浮盈=max_profit,出场日=d["date"].iloc[p].date())
        if entry_pos+BASE_HOLD>=n: return None
        p=entry_pos+BASE_HOLD
        return dict(收益=cl[p]/entry-1,出场类型="时间20天",持有天数=BASE_HOLD,最高浮盈=max_profit,出场日=d["date"].iloc[p].date())
    # dual
    holding=False
    end=min(entry_pos+TREND_HOLD,n-1)
    for p in range(scan_start,end+1):
        c,o,h=cl[p],op[p],hi[p]
        max_profit=max(max_profit,h/entry-1)
        if h>entry: ever=True
        if not holding:
            if c<=slpx: return dict(收益=c/entry-1,出场类型="止损",持有天数=p-entry_pos,最高浮盈=max_profit,出场日=d["date"].iloc[p].date())
            if h>=tppx:
                strong=(c>=ma[p] if not np.isnan(ma[p]) else False) and (c/entry-1)*100>=CLOSE_GAIN_MIN
                if strong:
                    holding=True
                    if p==end and end==n-1:
                        return dict(收益=c/entry-1,出场类型="趋势持仓中",持有天数=p-entry_pos,最高浮盈=max_profit,出场日=d["date"].iloc[p].date(),持仓中=True)
                    continue
                return dict(收益=max(o,tppx)/entry-1,出场类型="止盈+7%",持有天数=p-entry_pos,最高浮盈=max_profit,出场日=d["date"].iloc[p].date())
            if (p-entry_pos)>=OBS and not ever:
                return dict(收益=c/entry-1,出场类型="3天无浮盈",持有天数=p-entry_pos,最高浮盈=max_profit,出场日=d["date"].iloc[p].date())
            if (p-entry_pos)>=BASE_HOLD:
                return dict(收益=c/entry-1,出场类型="时间20天",持有天数=p-entry_pos,最高浮盈=max_profit,出场日=d["date"].iloc[p].date())
        else:
            if c<ma[p] and not np.isnan(ma[p]):
                return dict(收益=c/entry-1,出场类型="趋势破MA5",持有天数=p-entry_pos,最高浮盈=max_profit,出场日=d["date"].iloc[p].date())
            if (p-entry_pos)>=TREND_HOLD:
                return dict(收益=c/entry-1,出场类型="趋势40天",持有天数=p-entry_pos,最高浮盈=max_profit,出场日=d["date"].iloc[p].date())
    p=end
    is_open = holding and end==n-1
    return dict(收益=cl[p]/entry-1,出场类型="趋势持仓中" if is_open else "时间",持有天数=p-entry_pos,最高浮盈=max_profit,出场日=d["date"].iloc[p].date(),持仓中=is_open)

# precompute sim results for all signal rows
cache_sim={}
def get_sims(X,tag):
    rows=[]
    for _,r in X.iterrows():
        row={"代码":r["代码"],"信号日":r["信号日"]}
        for em in ("close","next_open"):
            for xm in ("baseline","dual"):
                t=sim(r["代码"],r["信号日"],em,xm)
                row[f"{em}|{xm}"]=t["收益"] if t else np.nan
                row[f"hold|{em}|{xm}"]=t["持有天数"] if t else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

S141=get_sims(X141,"141"); S37=get_sims(X37,"37")
for XX,SS,tag in [(X141,S141,"141"),(X37,S37,"37")]:
    diff=(SS["close|baseline"].values-XX["收益"].values)
    print(f"CHECK baseline close {tag}: max_abs_diff={np.nanmax(np.abs(diff)):.6f} nan={int(np.isnan(SS['close|baseline']).sum())}",flush=True)
res=[]
for tag,X,S in [("141笔",X141,S141),("37笔amp10",X37,S37)]:
    for mf in ("none","ma60","ma60_b40","ma60_b50"):
        if mf=="none": mask=pd.Series(True,index=X.index)
        else: mask=X["信号日"].isin(ALLOW[mf])
        for em in ("close","next_open"):
            for xm in ("baseline","dual"):
                col=f"{em}|{xm}"
                ret=S.loc[mask,col].dropna()
                if len(ret)==0: continue
                res.append(dict(样本=tag,市场过滤=mf,买入=em,出场=xm,n=len(ret),胜率=(ret>0).mean()*100,平均收益=ret.mean()*100,中位数=ret.median()*100,最大=ret.max()*100,最小=ret.min()*100,累加=ret.sum()*100,平均持有=S.loc[mask,f"hold|{em}|{xm}"].mean()))
R=pd.DataFrame(res)
R.to_csv("backtest_outputs/模型2_最优组合对照表.csv",index=False,encoding="utf-8-sig")
pd.set_option("display.width",320)
print(R.round(2).to_string(index=False))
# yearly for best candidates
for tag,X,S in [("141笔",X141,S141),("37笔amp10",X37,S37)]:
    print("\n== 分年度",tag,"==")
    for mf,em,xm in [("ma60","close","dual"),("ma60_b40","close","dual"),("ma60_b50","close","dual"),("ma60","next_open","dual"),("none","close","dual")]:
        mask=X["信号日"].isin(ALLOW[mf]) if mf!="none" else pd.Series(True,index=X.index)
        col=f"{em}|{xm}"; d=pd.DataFrame({"日":X["信号日"],"收益":S[col]}).loc[mask].dropna()
        d["年"]=pd.to_datetime(d["日"]).dt.year
        g=d.groupby("年")["收益"].agg(n="count",win=lambda x:(x>0).mean()*100,avg=lambda x:x.mean()*100)
        print(mf,em,xm, g.round(1).to_dict("index"))
# save best detail for 37: ma60_b40 close dual
best_mf="ma60_b40"; best_mask=X37["信号日"].isin(ALLOW[best_mf])
detail=X37[best_mask].copy(); detail["双模式收益"]=S37.loc[best_mask,"close|dual"].values; detail["双模式持有"]=S37.loc[best_mask,"hold|close|dual"].values
detail.to_excel("backtest_outputs/模型2_最优组合_amp10_MA60_双模式_37笔明细.xlsx",index=False)
print("\nbest detail saved")
