import os
import pandas as pd

CACHE_DIR = "kline_cache"
TARGET_DATE = pd.to_datetime("2025-07-03")

def check_cache():
    if not os.path.exists(CACHE_DIR):
        print(f"缓存目录 {CACHE_DIR} 不存在")
        return

    files = [f for f in os.listdir(CACHE_DIR) if f.endswith(".pkl")]
    print(f"缓存目录共 {len(files)} 个 pkl 文件\n")

    has_target = []
    no_target = []
    empty_files = []

    for f in files:
        path = os.path.join(CACHE_DIR, f)
        try:
            df = pd.read_pickle(path)
            if df is None or df.empty:
                empty_files.append(f)
                continue
            df["date"] = pd.to_datetime(df["date"])
            dmin, dmax = df["date"].min(), df["date"].max()
            if dmin <= TARGET_DATE <= dmax:
                has_target.append((f, dmin, dmax))
            else:
                no_target.append((f, dmin, dmax))
        except Exception as e:
            empty_files.append(f"{f} (读取失败: {e})")

    print(f"=== 包含 {TARGET_DATE.strftime('%Y-%m-%d')} 的缓存: {len(has_target)} 个 ===")
    for f, dmin, dmax in has_target[:20]:
        print(f"  {f}: {dmin.strftime('%Y-%m-%d')} ~ {dmax.strftime('%Y-%m-%d')}")
    if len(has_target) > 20:
        print(f"  ... 其余 {len(has_target)-20} 个省略")

    print(f"\n=== 不包含目标日期的缓存: {len(no_target)} 个 ===")
    for f, dmin, dmax in no_target[:20]:
        print(f"  {f}: {dmin.strftime('%Y-%m-%d')} ~ {dmax.strftime('%Y-%m-%d')}")
    if len(no_target) > 20:
        print(f"  ... 其余 {len(no_target)-20} 个省略")

    if empty_files:
        print(f"\n=== 空文件/读取失败: {len(empty_files)} 个 ===")
        for f in empty_files[:10]:
            print(f"  {f}")

if __name__ == "__main__":
    check_cache()