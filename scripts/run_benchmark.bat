@echo off
rem usage: scripts\run_benchmark.bat <gpu_label> [N1,N2,...]
if "%~1"=="" (echo usage: run_benchmark.bat ^<gpu_label^> [N1,N2,...] & exit /b 1)
set SIZES=%~2
if "%SIZES%"=="" set SIZES=128,256,384,512,768,1024,1536,2048,3072,4096,6144,8192
cd /d "%~dp0.."
if not exist results\new mkdir results\new
bench_all.exe %1 results\new\%1.csv %SIZES%
