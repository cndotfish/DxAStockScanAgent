# -*- coding: utf-8 -*-
"""模型二优化方案验证（只读缓存，不改主逻辑）。"""
import sys
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import numpy as np, pandas as pd
from types import SimpleNamespace
import backtest_engine as be
from stock_patterns import _full_period_bars, check_model2_daily_signal

def precompute_relaxed(df_d, mode):
    n=len(df_d); ok=np.zeros(n,bool)
    if n==0: return ok
    close=df_d["close"].to_numpy(float); dt=pd.to_datetime(df_d["date"]).dt
    m_vals=dt.to_period("M").astype(np.int64).to_numpy()
    _,m_idx=np.unique(m_vals,return_inverse=True); m_idx=m_idx.astype(np.int64)
    m_full=_full_period_bars(df_d,m_idx)
    mh=m_full["high"].to_numpy(float); ml=m_full["low"].to_numpy(float); mc=m_full["close"].to_numpy(float)
    mg=df_d.groupby(m_idx,sort=False); m_ph=mg["high"].cummax().to_numpy(float); m_pl=mg["low"].cummin().to_numpy(float)
    rmax11=pd.Series(mh).rolling(11,min_periods=1).max().to_numpy(float)
    rmin11=pd.Series(ml).rolling(11,min_periods=1).min().to_numpy(float)
    kp_m=np.maximum(m_idx-1,0)
    h12=np.where(m_idx>=1,np.maximum(rmax11[kp_m],m_ph),m_ph)
    l12=np.where(m_idx>=1,np.minimum(rmin11[kp_m],m_pl),m_pl)
    pos12=np.where(h12>l12,(close-l12)/(h12-l12),np.nan)
    has3m=m_idx>=2
    c1=np.full(n,np.nan); c2=np.full(n,np.nan)
    if has3m.any():
        c1[has3m]=mc[kp_m[has3m]]; c2[has3m]=mc[np.maximum(kp_m[has3m]-1,0)]
    c_hi=np.maximum(np.maximum(close,c1),c2); c_lo=np.minimum(np.minimum(close,c1),c2)
    amp=np.where(c_lo>0,(c_hi-c_lo)/c_lo,np.nan)
    t1_low=np.full(n,np.nan); t2_low=np.full(n,np.nan)
    if has3m.any():
        t1_low[has3m]=ml[kp_m[has3m]]; t2_low[has3m]=ml[np.maximum(kp_m[has3m]-1,0)]
    if mode=="base": m_low_ok=np.minimum(m_pl,t1_low)>=t2_low
    elif mode=="A": m_low_ok=m_pl>=t1_low
    elif mode=="B": m_low_ok=np.ones(n,bool)
    elif mode=="C": m_low_ok=np.minimum(m_pl,t1_low)>=t2_low*0.92
    else: raise ValueError(mode)
    w_vals=dt.to_period("W-FRI").astype(np.int64).to_numpy()
    _,w_idx=np.unique(w_vals,return_inverse=True); w_idx=w_idx.astype(np.int64)
    w_full=_full_period_bars(df_d,w_idx); w_low=w_full["low"].to_numpy(float)
    wg=df_d.groupby(w_idx,sort=False); w_pl=wg["low"].cummin().to_numpy(float)
    rmin4w=pd.Series(w_low).rolling(4,min_periods=1).min().to_numpy(float)
    kp_w=np.maximum(w_idx-1,0); prev4=rmin4w[np.maximum(w_idx-2,0)]
    w_ok=np.minimum(w_pl,w_low[kp_w])>=prev4
    ok=(m_idx>=5)&(w_idx>=7)&(pos12<=0.40)&(amp<=0.30)&m_low_ok&w_ok
    return ok

def daily_features(df,i):
    r=df.iloc[i]; t2=df.iloc[i-2]
    amt=df["amount"].astype(float); high=df["high"].astype(float)
    base5=amt.iloc[i-7:i-2].mean(); base20=amt.iloc[i-22:i-2].mean()
    rng=t2["high"]-t2["low"]; body=t2["close"]-t2["open"]
    w5=df.iloc[i-7:i-2]
    return dict(
        t2_vol20=t2["amount"]/base20 if base20>0 else np.nan,
        t2_vol5=t2["amount"]/base5 if base5>0 else np.nan,
        t0_vol5=r["amount"]/base5 if base5>0 else np.nan,
        t2_up=(t2["high"]-max(t2["open"],t2["close"]))/body if body>0 else np.nan,
        t2_clpos=(t2["close"]-t2["low"])/rng if rng>0 else np.nan,
        t2_cv5=(t2["close"]/high.iloc[i-7:i-2].max()-1)*100,
        p5rng=(w5["high"].max()-w5["low"].min())/w5["low"].min()*100,
        t0amp=(r["high"]-r["low"])/r["close"]*100,
    )

def main():
    symbols=be.list_cached_symbols(); print("stocks:",len(symbols),flush=True)
    MODES=("base","A","B","C")
    data=[]
    for s in symbols:
        df=be.load_history(s)
        if df is None or len(df)<60: continue
        masks={m:precompute_relaxed(df,m) for m in MODES}
        data.append((s,df,masks,df["date"].values.astype("datetime64[ns]")))
    print("loaded:",len(data),flush=True)
    cal=be.build_calendar([SimpleNamespace(dates_arr=d[3]) for d in data])
    dates=cal[(cal>=pd.Timestamp("2024-01-02"))&(cal<=pd.Timestamp("2026-12-21"))]
    print("dates:",len(dates),flush=True)
    rows=[]
    for di,D in enumerate(dates):
        if di%100==0: print("day",di,flush=True)
        for s,df,masks,darr in data:
            cutoff=int(np.searchsorted(darr,np.datetime64(D),side="right"))-1
            if cutoff+1<60: continue
            ms=[m for m in MODES if masks[m][cutoff]]
            if not ms: continue
            df90=df.iloc[max(0,cutoff-89):cutoff+1]
            if not check_model2_daily_signal(df90): continue
            t=be.evaluate_entry_model2(SimpleNamespace(symbol=s,df=df),cutoff)
            if t is None: continue
            f=daily_features(df,cutoff)
            for m in ms:
                row=dict(f); row.update({"mode":m,"代码":s,"信号日":t["信号日"],"收益":t["收益"],"出场类型":t["出场类型"],"持有天数":t["持有天数"]})
                rows.append(row)
    F=pd.DataFrame(rows)
    F.to_csv("backtest_outputs/model2_relax_raw_signals.csv",index=False,encoding="utf-8-sig")
    print("rows:",len(F),flush=True)
    for m in MODES:
        d=F[F["mode"]==m]
        if len(d)==0: print(m,"n=0"); continue
        r=d["收益"]
        print(f"{m}: n={len(d)} win={(r>0).mean()*100:.1f}% avg={r.mean()*100:.2f}% med={r.median()*100:.2f}%")
    print("done",flush=True)
if __name__=="__main__": main()
