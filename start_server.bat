@echo off
cd /d C:\Projects\xauusd_signal_app\backend
start "Signal Bot Server" python server.py
timeout /t 5 /nobreak
start "ngrok Tunnel" ngrok http 5000
