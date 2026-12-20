import akshare as ak
import pandas as pd
import numpy as np

def calc_macd_kdj(df):
    """计算日线 MACD 和 KDJ 指标"""
    # MACD (12, 26, 9)
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['DIF'] = ema12 - ema26
    df['DEA'] = df['DIF'].ewm(span=9, adjust=False).mean()
    df['MACD'] = (df['DIF'] - df['DEA']) * 2

    # KDJ (9, 3, 3)
    low_9 = df['low'].rolling(9).min()
    high_9 = df['high'].rolling(9).max()
    rsv = (df['close'] - low_9) / (high_9 - low_9) * 100
    df['K'] = rsv.ewm(com=2, adjust=False).mean()
    df['D'] = df['K'].ewm(com=2, adjust=False).mean()
    df['J'] = 3 * df['K'] - 2 * df['D']
    
    # 均线
    df['MA5'] = df['close'].rolling(5).mean()
    df['MA10'] = df['close'].rolling(10).mean()
    df['MA20'] = df['close'].rolling(20).mean()
    return df

def inspect_target_date(symbol, target_date):
    """查看特定股票在指定买点日期前后的精确量化特征"""
    tx_symbol = f"sh{symbol}" if symbol.startswith(('60', '68')) else f"sz{symbol}"
    df = ak.stock_zh_a_hist_tx(symbol=tx_symbol, start_date="20260101", end_date="20261219", adjust="qfq")
    df['date'] = df['date'].astype(str)
    df['pct_chg'] = df['close'].pct_change() * 100
    df = calc_macd_kdj(df)
    
    idx_list = df[df['date'] == target_date].index.tolist()
    if not idx_list:
        print(f"未找到 {symbol} 在 {target_date} 的数据（可能为非交易日）")
        return
        
    idx = idx_list[0]
    sub = df.iloc[idx-5 : idx+2][['date', 'close', 'pct_chg', 'amount', 'MA5', 'MA20', 'DIF', 'MACD', 'K', 'D', 'J']]
    print(f"\n====== {symbol} 在 {target_date} 前后的精确盘面指标 ======")
    print(sub.round(3).to_string(index=False))

if __name__ == "__main__":
    # 对比验证你的三个经典案例
    #inspect_target_date("000100", "2026-11-16")  # TCL科技
    #inspect_target_date("002984", "2026-11-25")  # 森麒麟
    #inspect_target_date("600415", "2026-07-17")  # 小商品城
    inspect_target_date("002539", "2026-07-21")
