@echo off
cd /d %~dp0
if not exist data mkdir data
python run_daily_scan.py --mode auto >> data\daily_scan.log 2>&1
