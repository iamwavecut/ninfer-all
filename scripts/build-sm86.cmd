@echo off
REM ============================================================
REM build-sm86.cmd - our RTX 3090 Ti (sm_86) build wrapper
REM Wraps scripts\build-native.bat with the correct overrides for
REM this machine: VS2022 BuildTools (MSVC 14.44), CUDA 13.5, arch 86.
REM docs\build-windows.md: sm86 MUST build from the VS2022 env
REM (CUDA refuses MSVC v145 / VS2026 for 86 and 89).
REM
REM Usage:
REM   scripts\build-sm86.cmd configure
REM   scripts\build-sm86.cmd build
REM   scripts\build-sm86.cmd target ninfer-serve [more targets]
REM ============================================================
if not defined NINFER_VCVARS set "NINFER_VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not defined NINFER_GENERATOR set "NINFER_GENERATOR=Visual Studio 17 2022"
if not defined NINFER_CUDA_PATH set "NINFER_CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
if not defined NINFER_CUDA_ARCH set "NINFER_CUDA_ARCH=86"
call "%~dp0build-native.bat" %*
exit /b %errorlevel%