"""
回补 kline_cache/ 历史日线缓存（默认回补 scanner.HISTORY_DAYS 天，约5.5年）
==========================================================================
现有增量更新逻辑只会从缓存最后一天往后拉，不会向前补历史。
本脚本按 全量区间 重新拉取每只已缓存股票的前复权日线并覆盖本地 pkl，
补齐月线 MA20、周线 MA60 等大周期指标所需的历史长度。

用法：
    python backfill_cache.py                    # 全市场回补，默认 2000 天
    python backfill_cache.py --limit 50         # 冒烟测试前50只
    python backfill_cache.py --days 2000 --sleep 0.2
"""
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import pandas as pd
from tqdm import tqdm

import a_stock_scanner as scanner


BASE_COLS = ["date", "open", "close", "high", "low", "volume", "amount"]


def fetch_with_retry(symbol, start_str, end_str, retries=3):
    last_err = None
    for attempt in range(retries):
        try:
            df = scanner._fetch_raw_qfq(symbol, start_str, end_str)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            last_err = e
        time.sleep(0.5 * (attempt + 1))
    if last_err is not None:
        print(f"  [WARN] {symbol} 拉取失败: {last_err}")
    return None


def process_one(sym, start_str, end_str, sleep, skip_done=True):
    path = os.path.join(scanner.CACHE_DIR, f"{sym}.pkl")
    if skip_done and os.path.exists(path):
        try:
            old = pd.read_pickle(path)
            if old is not None and not old.empty:
                old_min = pd.to_datetime(old["date"]).min()
                # 已覆盖到目标起点附近（容忍节假日/上市日差异）则跳过，便于断点续跑
                if old_min <= pd.to_datetime(start_str) + pd.Timedelta(days=15):
                    return sym, "already"
        except Exception:
            pass
    df = fetch_with_retry(sym, start_str, end_str)
    time.sleep(sleep)
    if df is None or df.empty:
        return sym, "failed"

    df["date"] = pd.to_datetime(df["date"])
    df = (
        df.sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )
    df = df[df["date"] <= pd.to_datetime(end_str)]
    if len(df) < 60:
        return sym, "skipped"

    cols = [c for c in BASE_COLS if c in df.columns]
    tmp_path = path + ".tmp"
    df[cols].to_pickle(tmp_path)
    os.replace(tmp_path, path)
    return sym, "ok"


def main():
    parser = argparse.ArgumentParser(description="回补本地日线缓存历史")
    parser.add_argument("--days", type=int, default=scanner.HISTORY_DAYS,
                        help=f"向前回补自然日天数，默认 {scanner.HISTORY_DAYS}")
    parser.add_argument("--start", default=None, help="起始日期 YYYYMMDD，优先级高于 --days")
    parser.add_argument("--end", default=None, help="结束日期 YYYYMMDD，默认今天")
    parser.add_argument("--sleep", type=float, default=scanner.REQUEST_SLEEP,
                        help="每次请求间隔秒数")
    parser.add_argument("--workers", type=int, default=4, help="并发线程数，默认 4")
    parser.add_argument("--no-skip", action="store_true", help="不跳过已覆盖目标起点的缓存（强制重拉）")
    parser.add_argument("--limit", type=int, default=None, help="仅处理前N只（冒烟测试）")
    args = parser.parse_args()

    scanner.ensure_cache_dir()
    symbols = sorted(
        f[:-4] for f in os.listdir(scanner.CACHE_DIR) if f.endswith(".pkl")
    )
    if args.limit:
        symbols = symbols[: args.limit]

    end_dt = datetime.strptime(args.end, "%Y%m%d") if args.end else datetime.now()
    if args.start:
        start_dt = datetime.strptime(args.start, "%Y%m%d")
    else:
        start_dt = end_dt - timedelta(days=args.days)
    start_str = start_dt.strftime("%Y%m%d")
    end_str = end_dt.strftime("%Y%m%d")

    print(
        f"待回补股票: {len(symbols)} 只，区间: {start_str} ~ {end_str}，"
        f"并发 {args.workers}，请求间隔 {args.sleep}s"
    )

    ok, skipped, failed, already = 0, 0, [], 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(process_one, sym, start_str, end_str, args.sleep, not args.no_skip)
            for sym in symbols
        ]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="回补历史"):
            try:
                sym, status = fut.result()
            except Exception as e:
                failed.append(str(e))
                continue
            if status == "ok":
                ok += 1
            elif status == "skipped":
                skipped += 1
            elif status == "already":
                already += 1
            else:
                failed.append(sym)

    print(
        f"\n回补完成：成功 {ok} 只，已有足够历史跳过 {already} 只，"
        f"数据不足跳过 {skipped} 只，失败 {len(failed)} 只"
    )
    if failed:
        print("失败代码/原因（前30条）:", failed[:30])


if __name__ == "__main__":
    main()
