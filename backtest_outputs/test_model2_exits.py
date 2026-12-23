# -*- coding: utf-8 -*-
"""在优化后 37 笔 amp10 信号上比较不同卖出规则（只改出场，不改信号）。"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
import backtest_engine as be

X=pd.read_excel("backtest_outputs/回测明细_模型2_SL3_TP7_持有20_amp10_20231222_20261222.xlsx")
X["代码"]=X["代码"].astype(str).str.zfill(6); X["信号日"]=pd.to_datetime(X["信号日"])
cache={}
def get(code):
    if code not in cache:
        d=be.load_history(code); d["date"]=pd.to_datetime(d["date"]); cache[code]=d
    return cache[code]

def simulate(code, D, mode="baseline", max_hold=20, sl=3.0, tp=7.0, obs=3,
             trail_pct=5.0, ma_col="MA5", partial_frac=0.5, next_open_exit=False,
             breakeven_after_tp=True):
    d=get(code)
    i=d.index[d["date"]==D][0]
    entry=float(d["close"].iloc[i])
    n=len(d)
    end=min(i+max_hold, n-1)
    if i+1>end: return None
    high=d["high"].to_numpy(float); low=d["low"].to_numpy(float); op=d["open"].to_numpy(float)
    cl=d["close"].to_numpy(float); ma=d[ma_col].to_numpy(float)
    sl_px=entry*(1-sl/100); tp_px=entry*(1+tp/100)
    ever_profit=False
    max_profit=0.0; max_profit_day=None
    entry_price=entry
    if mode=="baseline":
        exit_type=None; exit_px=None; exit_pos=None
        for p in range(i+1,end+1):
            hi,opn,c=high[p],op[p],cl[p]
            max_profit=max(max_profit,hi/entry-1)
            if hi>entry: ever_profit=True
            if c<=sl_px:
                exit_type,exit_px,exit_pos="止损",c,p; break
            if hi>=tp_px:
                exit_type,exit_px,exit_pos="止盈",max(opn,tp_px),p; break
            if (p-i)>=obs and not ever_profit:
                exit_type,exit_px,exit_pos="3天无浮盈",c,p; break
        if exit_type is None:
            if i+max_hold>n-1: return None
            exit_type,exit_px,exit_pos="时间20天",cl[end],end
        return dict(code=code, signal=D.date(), ret=exit_px/entry-1, exit_type=exit_type,
                    exit_date=d["date"].iloc[exit_pos].date(), hold=exit_pos-i, max_profit=max_profit)
    elif mode.startswith("ma"):
        # 初始-3%止损；每日收盘跌破 MA5/MA10 卖出（可次日开盘）
        for p in range(i+1,end+1):
            c=cl[p]; hi=high[p]; ma_v=ma[p]
            max_profit=max(max_profit,hi/entry-1)
            if c<=sl_px:
                return dict(code=code, signal=D.date(), ret=c/entry-1, exit_type="止损",
                            exit_date=d["date"].iloc[p].date(), hold=p-i, max_profit=max_profit)
            if c<ma_v and not np.isnan(ma_v):
                if next_open_exit and p+1<n:
                    px=op[p+1]; ep=p+1; et="跌破MA5次日开"
                else:
                    px=c; ep=p; et="跌破MA5收盘"
                return dict(code=code, signal=D.date(), ret=px/entry-1, exit_type=et,
                            exit_date=d["date"].iloc[ep].date(), hold=ep-i, max_profit=max_profit)
        # end of max window
        ep=end; px=cl[ep]
        return dict(code=code, signal=D.date(), ret=px/entry-1, exit_type=f"时间{max_hold}天",
                    exit_date=d["date"].iloc[ep].date(), hold=ep-i, max_profit=max_profit)
    elif mode=="trail_close":
        # 最高收盘价回撤 trail_pct% 卖出；初始-3%止损
        hc=entry
        for p in range(i+1,end+1):
            c=cl[p]; hi=high[p]
            max_profit=max(max_profit,hi/entry-1)
            hc=max(hc,c)
            if c<=sl_px:
                return dict(code=code, signal=D.date(), ret=c/entry-1, exit_type="止损",
                            exit_date=d["date"].iloc[p].date(), hold=p-i, max_profit=max_profit)
            if c<=hc*(1-trail_pct/100):
                return dict(code=code, signal=D.date(), ret=c/entry-1, exit_type=f"收盘回撤{trail_pct:g}%",
                            exit_date=d["date"].iloc[p].date(), hold=p-i, max_profit=max_profit)
        ep=end; px=cl[ep]
        return dict(code=code, signal=D.date(), ret=px/entry-1, exit_type=f"时间{max_hold}天",
                    exit_date=d["date"].iloc[ep].date(), hold=ep-i, max_profit=max_profit)
    elif mode=="partial_ma":
        # 达到+7%先卖 partial_frac，剩余按跌破MA5收盘卖出；未达+7%按原始baseline
        base=simulate(code,D,"baseline",max_hold,sl,tp,obs)
        hit=None
        for p in range(i+1,end+1):
            if high[p]>=tp_px:
                hit=p; break
        if hit is None:
            return base
        # sold part at tp (same day handling as baseline)
        part_px=max(op[hit],tp_px)
        hc=entry; rest_px=None; rest_pos=None
        stop_px=entry if breakeven_after_tp else sl_px
        for p in range(hit, end+1):
            c=cl[p]; hi=high[p]
            max_profit=max(max_profit,hi/entry-1)
            if p==hit:
                # if close below MA5 same day, exit rest at close
                if c<ma[p]: rest_px,rest_pos,typ=c,p,"剩余跌破MA5"; break
                continue
            if c<=stop_px:
                rest_px,rest_pos,typ=c,p,"剩余保本止损"; break
            if c<ma[p]:
                rest_px,rest_pos,typ=c,p,"剩余跌破MA5"; break
        if rest_px is None:
            rest_px,rest_pos,typ=cl[end],end,"剩余时间到期"
        ret=partial_frac*(part_px/entry-1)+(1-partial_frac)*(rest_px/entry-1)
        return dict(code=code, signal=D.date(), ret=ret, exit_type=f"半仓+{tp:g}%/剩余{typ}",
                    exit_date=d["date"].iloc[rest_pos].date(), hold=rest_pos-i, max_profit=max_profit)

def run(label, **kw):
    rows=[]
    for _,r in X.iterrows():
        t=simulate(r["代码"],r["信号日"],**kw)
        if t: rows.append(t)
    df=pd.DataFrame(rows); ret=df["ret"]
    print(f"{label:42s} n={len(df):2d} win={(ret>0).mean()*100:5.1f}% avg={ret.mean()*100:6.2f}% med={ret.median()*100:6.2f}% max={ret.max()*100:6.2f}% min={ret.min()*100:6.2f}% hold={df['hold'].mean():4.1f}")
    return df

print("=== 37笔 amp10 信号，不同出场规则 ===")
base=run("baseline TP7/SL3/obs3/hold20")
run("MA5收盘跌破 + SL3 hold20", mode="ma",ma_col="MA5",max_hold=20)
run("MA5跌破次日开盘 + SL3 hold20", mode="ma",ma_col="MA5",max_hold=20,next_open_exit=True)
run("MA5收盘跌破 + SL3 hold40", mode="ma",ma_col="MA5",max_hold=40)
run("MA10收盘跌破 + SL3 hold20", mode="ma",ma_col="MA10",max_hold=20)
run("MA10收盘跌破 + SL3 hold40", mode="ma",ma_col="MA10",max_hold=40)
for tr in (4,5,6,8):
    run(f"最高收盘回撤{tr}% + SL3 hold20", mode="trail_close",trail_pct=tr,max_hold=20)
for tr in (5,6,8):
    run(f"最高收盘回撤{tr}% + SL3 hold40", mode="trail_close",trail_pct=tr,max_hold=40)
run("半仓+7% + 剩余MA5 hold20", mode="partial_ma",partial_frac=0.5,max_hold=20)
run("1/3仓+7% + 剩余MA5 hold20", mode="partial_ma",partial_frac=1/3,max_hold=20)
run("半仓+7% + 剩余MA5 hold40", mode="partial_ma",partial_frac=0.5,max_hold=40)
run("半仓+7% + 剩余MA5 hold60", mode="partial_ma",partial_frac=0.5,max_hold=60)

print("\n=== 002984 森麒麟 各规则 ===")
for lab,kw in [("baseline",dict()),("MA5 hold20",dict(mode="ma",ma_col="MA5",max_hold=20)),
               ("MA5 hold40",dict(mode="ma",ma_col="MA5",max_hold=40)),
               ("MA10 hold40",dict(mode="ma",ma_col="MA10",max_hold=40)),
               ("trail5 hold20",dict(mode="trail_close",trail_pct=5,max_hold=20)),
               ("trail6 hold40",dict(mode="trail_close",trail_pct=6,max_hold=40)),
               ("半仓+7%+MA5 hold20",dict(mode="partial_ma",partial_frac=0.5,max_hold=20)),
               ("半仓+7%+MA5 hold40",dict(mode="partial_ma",partial_frac=0.5,max_hold=40))]:
    t=simulate("002984",pd.Timestamp("2026-11-25"),**kw)
    print(f"{lab:24s} ret={t['ret']*100:6.2f}% exit={t['exit_date']} {t['exit_type']} hold={t['hold']} maxprofit={t['max_profit']*100:.2f}%")
