@echo off
cd /d "%~dp0"
set EDGEONE=1
npm run docs:dev -- --host 127.0.0.1 --port 5173 --strictPort
