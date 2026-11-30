@echo off
cd /d "%~dp0"
echo ============================================================
echo P02 - PROSES SEMUA VIDEO (11 VIDEO, 1 KOMBINASI)
echo Default: MOG2 + Centroid Tracking
echo ============================================================
python -m src.run_all_videos
if errorlevel 1 (
    echo.
    echo Proses selesai dengan error. Periksa pesan di atas.
) else (
    echo.
    echo Selesai. Buka results\ALL_VIDEO_RESULTS\index.html
    echo atau PUTAR_SEMUA_VIDEO.m3u untuk memutar semua hasil.
)
pause
