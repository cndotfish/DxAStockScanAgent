# -*- coding: utf-8 -*-
"""模型二“双模式出场”回测：同一批信号，对比原 TP7/SL3/obs3/hold20 与强收盘转趋势持有。"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
import backtest_engine as be

TP, SL, OBS, BASE_HOLD, TREND_HOLD = 7.0, 3.0, 3, 20, 40
CLOSE_GAIN_MIN = 4.0   # 首次触及+7%当日，收盘浮盈>=4% 且收盘>=MA5 → 转趋势持有

cache={}
def get(code):
    if code not in cache:
        d=be.load_history(code); d["date"]=pd.to_datetime(d["date"]); cache[code]=d
    return cache[code]

def sim_dual(code, D):
    d=get(code); i=d.index[d["date"]==D][0]; n=len(d); entry=float(d["close"].iloc[i])
    end=min(i+TREND_HOLD, n-1); last_date=d["date"].iloc[n-1].date()
    hi=d["high"].to_numpy(float); op=d["open"].to_numpy(float); cl=d["close"].to_numpy(float); ma=d["MA5"].to_numpy(float)
    slpx=entry*(1-SL/100); tppx=entry*(1+TP/100)
    ever=False; holding=False; max_profit=0.0
    def out(px,typ,is_open=False):
        ed,ep,pos=px
        return dict(新出场日=ed, 新卖出价=round(ep,2), 新收益=round(ep/entry-1,4),
                    新出场类型=typ, 新持有天数=pos-i, 新最高浮盈=round(max_profit,4), 持仓中=is_open)
    for p in range(i+1,end+1):
        c,o,h,l=cl[p],op[p],hi[p],d["low"].iloc[p]
        if h>entry: ever=True
        max_profit=max(max_profit,h/entry-1)
        if not holding:
            if c<=slpx:
                return out((d["date"].iloc[p].date(),c,p),'止损')
            if h>=tppx:
                strong=(c>=ma[p] if not np.isnan(ma[p]) else False) and (c/entry-1)*100>=CLOSE_GAIN_MIN
                if strong:
                    holding=True
                    if p==end:
                        return out((d["date"].iloc[p].date(),c,p),f'持仓中(截至{last_date})',True)
                    continue
                return out((d["date"].iloc[p].date(),max(o,tppx),p),'止盈+7%')
            if (p-i)>=OBS and not ever:
                return out((d["date"].iloc[p].date(),c,p),'3天无浮盈')
            if (p-i)>=BASE_HOLD:
                return out((d["date"].iloc[p].date(),c,p),f'时间{BASE_HOLD}天')
        else:
            if c<ma[p] and not np.isnan(ma[p]):
                return out((d["date"].iloc[p].date(),c,p),'趋势模式破MA5')
            if (p-i)>=TREND_HOLD:
                return out((d["date"].iloc[p].date(),c,p),f'趋势模式时间{TREND_HOLD}天')
    # reached data end while trend holding
    if holding:
        p=end
        return out((d["date"].iloc[p].date(),cl[p],p),f'趋势持仓中(截至{last_date})',True)
    return None

def run(xlsx_name, out_prefix):
    X=pd.read_excel(f"backtest_outputs/{xlsx_name}")
    X["代码"]=X["代码"].astype(str).str.zfill(6); X["信号日"]=pd.to_datetime(X["信号日"])
    rows=[]
    for _,r in X.iterrows():
        nw=sim_dual(r["代码"],r["信号日"])
        if nw is None: continue
        row={
            "代码":r["代码"], "信号日":r["信号日"].date(),
            "买入价":round(float(r["入场价"]),2),
            "原卖出日":pd.to_datetime(r["出场日"]).date(), "原卖出价":round(float(r["出场价"]),2),
            "原收益":round(float(r["收益"]),4), "原出场类型":r["出场类型"], "原持有天数":int(r["持有天数"]),
            "原最高浮盈":round(float(r["最高浮盈"]),4),
        }
        row.update(nw); row["收益变化"]=round(row["新收益"]-row["原收益"],4)
        rows.append(row)
    D=pd.DataFrame(rows)
    D.to_excel(f"backtest_outputs/{out_prefix}.xlsx", index=False)
    D.to_csv(f"backtest_outputs/{out_prefix}.csv", index=False, encoding="utf-8-sig")
    print(f"\n===== {out_prefix} (n={len(D)}) =====")
    for lab,col in [("原规则","原收益"),("双模式规则","新收益")]:
        r=D[col]; print(f"{lab:8s} win={(r>0).mean()*100:5.1f}% avg={r.mean()*100:6.2f}% med={r.median()*100:6.2f}% max={r.max()*100:6.2f}% min={r.min()*100:6.2f}% sum={r.sum()*100:7.1f}%")
    print("出场类型:"); print(D["新出场类型"].value_counts().to_string())
    D["年"]=pd.to_datetime(D["信号日"]).dt.year
    print("分年度新规则:"); print(D.groupby("年")["新收益"].agg(n="count",win=lambda s:(s>0).mean(),avg="mean",med="median").round(4).to_string())
    print("改善笔数:",(D["收益变化"]>1e-9).sum(),"变差:",(D["收益变化"]<-1e-9).sum(),"不变:",(abs(D["收益变化"])<1e-9).sum())
    return D

D37=run("回测明细_模型2_SL3_TP7_持有20_amp10_20231222_20261222.xlsx","双模式出场_模型2_amp10_37笔明细")
D141=run("回测明细_模型2_SL3_TP7_持有20_20231222_20261222.xlsx","双模式出场_模型2_全样本141笔明细")
print("\n=== 37笔逐笔明细 ===")
cols=["代码","信号日","买入价","原卖出日","原卖出价","原收益","原出场类型","原持有天数","新卖出日","新卖出价","新收益","新出场类型","新持有天数","收益变化"]
print(D37[cols].to_string(index=False))
