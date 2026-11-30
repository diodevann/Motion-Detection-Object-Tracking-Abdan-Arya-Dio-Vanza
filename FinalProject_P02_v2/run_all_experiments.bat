@echo off
cd /d "%~dp0"
echo ============================================================
echo P02 - PROSES SELURUH DATASET DENGAN 4 KOMBINASI ALGORITMA
echo 11 video x 4 kombinasi = hingga 44 video hasil
 echo Estimasi waktu dan ukuran output lebih besar.
echo ============================================================
python -m src.run_all_videos --all-combinations
if errorlevel 1 (
    echo.
    echo Proses selesai dengan error. Periksa pesan di atas.
) else (
    echo.
    echo Selesai. Buka results\ALL_VIDEO_RESULTS\index.html
    echo atau PUTAR_SEMUA_VIDEO.m3u untuk memutar semua hasil.
)
pause
