import os
import pandas as pd

CACHE_DIR = "kline_cache"
TARGET = pd.Timestamp("2025-07-03")

files = sorted(f for f in os.listdir(CACHE_DIR) if f.endswith(".pkl"))
print(f"缓存文件数: {len(files)}")

bad_range = []
bad_rows = []
bad_cols = []
ok_count = 0
rows_stats = []

required_cols = {"date", "open", "close", "high", "low", "volume", "amount"}

for f in files:
    path = os.path.join(CACHE_DIR, f)
    try:
        df = pd.read_pickle(path)
    except Exception as e:
        bad_cols.append((f, f"读取失败: {e}"))
        continue

    if df is None or df.empty:
        bad_rows.append((f, 0))
        continue

    missing = required_cols - set(df.columns)
    if missing:
        bad_cols.append((f, f"缺列: {missing}"))
        continue

    df["date"] = pd.to_datetime(df["date"])
    dmin, dmax = df["date"].min(), df["date"].max()
    n_le_target = (df["date"] <= TARGET).sum()
    rows_stats.append(len(df))

    if dmin > pd.Timestamp("2024-01-01"):
        bad_range.append((f, dmin.date(), dmax.date(), len(df)))
    if n_le_target < 60:
        bad_rows.append((f, n_le_target))
    else:
        ok_count += 1

print(f"\n=== 汇总 ===")
print(f"正常（<=2025-07-03 行数 >= 60 且起点 <= 2024-01-01）: {ok_count}")
print(f"起点过晚: {len(bad_range)}")
print(f"目标日前行数不足60: {len(bad_rows)}")
print(f"列缺失/读取失败: {len(bad_cols)}")

if rows_stats:
    import statistics
    print(f"行数统计: min={min(rows_stats)}, max={max(rows_stats)}, 中位数={statistics.median(rows_stats)}")

if bad_range:
    print("\n--- 起点过晚的股票（前20） ---")
    for f, dmin, dmax, n in bad_range[:20]:
        print(f"  {f}: {dmin} ~ {dmax}, 共{n}行")

if bad_rows:
    print("\n--- 目标日前行数不足60（前20） ---")
    for f, n in bad_rows[:20]:
        print(f"  {f}: <=2025-07-03 仅{n}行")

if bad_cols:
    print("\n--- 列缺失/读取失败（前20） ---")
    for f, msg in bad_cols[:20]:
        print(f"  {f}: {msg}")

# 单独看 603733
p = os.path.join(CACHE_DIR, "603733.pkl")
print("\n=== 603733 专项 ===")
if os.path.exists(p):
    df = pd.read_pickle(p)
    df["date"] = pd.to_datetime(df["date"])
    print("日期范围:", df["date"].min().date(), "~", df["date"].max().date())
    print("总行数:", len(df))
    print("<=2025-07-03 行数:", (df["date"] <= TARGET).sum())
    print(df[(df["date"] >= "2025-06-25") & (df["date"] <= "2025-07-03")][
        ["date","open","close","high","low","volume","amount"]
    ].to_string(index=False))
else:
    print("603733.pkl 不存在（可能不在前100只里）")