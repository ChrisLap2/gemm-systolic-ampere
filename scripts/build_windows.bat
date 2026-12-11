@echo off
rem builds bench_all.exe; run from an "x64 Native Tools Command Prompt for VS"
where cl >nul 2>nul || (echo cl.exe not found: open an "x64 Native Tools Command Prompt for VS" first & exit /b 1)
cd /d "%~dp0..\src"
nvcc -O3 -arch=sm_86 -std=c++17 -Xcompiler "/utf-8" ^
  bench_all.cu impl1_naive.cu impl2_tiled.cu impl3_systolic_os.cu impl4_systolic_wavefront.cu ^
  impl5_systolic_advanced.cu impl6_cublas.cu impl7_strassen.cu ^
  -lcublas -o "%~dp0..\bench_all.exe"
exit /b %errorlevel%
