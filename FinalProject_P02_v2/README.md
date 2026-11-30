# Final Project P02 — Motion Detection & Object Tracking

Program Python untuk memproses 11 video MOV kelompok dan membandingkan:

- **Motion detection:** Frame Differencing vs MOG2.
- **Object tracking:** Centroid Tracking vs Lucas–Kanade Optical Flow.
- **Evaluasi:** Precision, Recall, F1-score, IoU, position error, ID switches, dan FPS (ground truth diperlukan untuk metrik akurasi).

> **Batasan metode:** Frame Differencing dan MOG2 mendeteksi perubahan/foreground, bukan mengenali kelas manusia. Objek bergerak lain, perubahan cahaya, atau background dinamis dapat ikut terdeteksi. Program ini adalah sistem motion detection + tracking klasik, bukan human detector berbasis AI.

## 1. Struktur folder

```text
FinalProject_P02_v2/
├── requirements.txt
├── README.md
├── run_one.bat
├── run_matrix.bat
├── src/
│   ├── main.py
│   ├── detectors.py
│   ├── trackers.py
│   ├── evaluation.py
│   ├── evaluate.py
│   ├── run_matrix.py
│   └── plot_results.py
├── tools/
│   └── annotate_video.py
├── dataset/
│   ├── raw/                 # 11 video asli MOV dan ListVideo.txt
│   ├── annotations/         # CSV ground truth
│   └── video_manifest.csv   # pemetaan skenario (cek kembali labelnya)
└── results/                 # output program
```

## 2. Instalasi (Windows / VS Code)

Disarankan Python 3.10 atau 3.11.

Buka terminal pada folder utama proyek, lalu jalankan:

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Video asli menggunakan MOV/HEVC (H.265). OpenCV perlu backend FFmpeg yang dapat membaca HEVC. Paket `opencv-python` umumnya sudah menyertakan dukungan FFmpeg, tetapi dukungan codec dapat berbeda menurut sistem. Uji pembacaan video terlebih dahulu. Jika gagal, konversi salinan video ke MP4/H.264 menggunakan FFmpeg; jangan menghapus atau mengganti file asli.

## 3. Jalankan satu video (langkah pertama)

Contoh MOG2 + Centroid Tracking:

```bash
python -m src.main --video dataset/raw/IMG_2031.MOV --detector mog2 --tracker centroid
```

Contoh Frame Differencing + Centroid Tracking:

```bash
python -m src.main --video dataset/raw/IMG_2031.MOV --detector frame_diff --tracker centroid
```

Contoh MOG2 + Lucas–Kanade:

```bash
python -m src.main --video dataset/raw/IMG_2038.MOV --detector mog2 --tracker lk
```

Contoh Frame Differencing + Lucas–Kanade:

```bash
python -m src.main --video dataset/raw/IMG_2049.MOV --detector frame_diff --tracker lk
```

Gunakan `--show` untuk melihat preview secara langsung:

```bash
python -m src.main --video dataset/raw/IMG_2031.MOV --detector mog2 --tracker centroid --show
```

## 4. Pengaturan default

| Parameter | Default | Keterangan |
|---|---:|---|
| `--target-fps` | 30 | Target FPS proses; input 59.94/60 FPS disampling mendekati 30 FPS |
| `--max-width` | 960 | Lebar proses; rasio aspek dipertahankan sehingga 1920×1080 menjadi 960×540 |
| `--threshold` | 22 | Threshold Frame Differencing |
| `--history` | 300 | Panjang history MOG2 |
| `--var-threshold` | 64 | Sensitivitas MOG2; semakin kecil umumnya semakin sensitif |
| `--warmup-seconds` | 2.0 | Mask MOG2 diabaikan selama warm-up awal |
| `--min-area` | 1600 | Kontur lebih kecil dari nilai ini diabaikan |
| `--max-disappeared` | 12 | Jumlah frame proses sebelum ID track yang hilang dihapus |
| `--max-distance` | 150 | Gate jarak pencocokan track (piksel pada frame proses) |

Parameter di atas adalah **nilai awal untuk diuji**, bukan hasil optimasi final. Jangan mengubah parameter antar-metode secara tidak tercatat. Saat membandingkan dua detektor, gunakan video dan pengaturan umum yang sama.

Contoh tuning:

```bash
python -m src.main --video dataset/raw/IMG_2040.MOV --detector mog2 --tracker centroid --var-threshold 24 --min-area 700 --max-distance 180
```

## 5. Output

Setiap proses menghasilkan folder, misalnya:

```text
results/IMG_2031_mog2_centroid/
├── annotated.mp4       # video dengan bounding box, ID, centroid, dan kecepatan
├── detections.csv      # deteksi aktual yang diamati pada frame tersebut
├── tracking.csv        # track aktual dan prediksi sementara saat deteksi hilang
├── metrics.csv         # waktu proses/FPS; metrik akurasi kosong sebelum ada GT
└── summary.json        # metadata video dan konfigurasi yang digunakan
```

Warna bounding box:

- **Hijau:** objek terdeteksi pada frame saat ini.
- **Kuning:** posisi track dipertahankan/prediksi sementara (terutama pada Lucas–Kanade).

`speed_px_s` adalah kecepatan dalam **pixel/detik**, bukan m/s atau km/jam. Untuk mengubah ke satuan fisik diperlukan kalibrasi skala dan perspektif kamera.

## 6. Jalankan semua 11 video untuk satu kombinasi metode

```bash
python -m src.main --video all --detector mog2 --tracker centroid
```

Program membuat satu folder output per video dan `results/batch_summary.csv`.


## 7. Jalankan SEMUA video dan simpan hasil dalam satu folder

Untuk memproses seluruh video tanpa menjalankan perintah satu per satu, gunakan: 

```bash
python -m src.run_all_videos
```

Perintah default memproses seluruh video di `dataset/raw` menggunakan **MOG2 + Centroid Tracking**. Semua hasil dikumpulkan di satu folder: `results/ALL_VIDEO_RESULTS/`. Program juga membuat video kompilasi yang memutar semua hasil secara berurutan.

Di Windows, cukup klik dua kali `run_all_videos.bat`. Setelah proses selesai, buka: 

- `results/ALL_VIDEO_RESULTS/compilations/ALL_MOG2_CENTROID.mp4` untuk satu video gabungan yang berisi seluruh rekaman hasil.
- `results/ALL_VIDEO_RESULTS/index.html` lalu klik **Putar Semua** untuk memutar klip hasil satu per satu secara otomatis di browser.
- `results/ALL_VIDEO_RESULTS/PUTAR_SEMUA_VIDEO.m3u` untuk membuka playlist di VLC dan memutar seluruh klip secara berurutan.
- `results/ALL_VIDEO_RESULTS/videos/` untuk melihat seluruh file video hasil secara terpisah.

Struktur output batch:

```text
results/ALL_VIDEO_RESULTS/
├── videos/                 # Semua annotated video, satu folder
├── compilations/           # Video gabungan seluruh klip
├── data/                   # CSV detections, tracking, dan metrics
├── summaries/              # Ringkasan JSON setiap video
├── batch_summary.csv       # Ringkasan seluruh video
├── PUTAR_SEMUA_VIDEO.m3u   # Playlist VLC
└── index.html              # Pemutar playlist di browser
```

Jika ingin menguji **seluruh 4 kombinasi algoritma** (2 detector x 2 tracker) untuk semua video, jalankan:

```bash
python -m src.run_all_videos --all-combinations
```

Atau klik dua kali `run_all_experiments.bat`. Dengan 11 video, mode ini menghasilkan hingga 44 klip, empat video kompilasi per kombinasi, dan satu kompilasi besar `ALL_44_EXPERIMENTS.mp4`. Mode ini memerlukan waktu proses dan ruang penyimpanan yang lebih besar.

Untuk uji cepat pada dua video:

```bash
python -m src.run_all_videos --limit 2
```

Untuk memilih kombinasi lain, misalnya Frame Differencing + Lucas-Kanade:

```bash
python -m src.run_all_videos --detector frame_diff --tracker lk
```

Catatan: video kompilasi menyisipkan kartu judul antarvideo sehingga batas setiap skenario terlihat jelas. File kompilasi disimpan sebagai MP4 menggunakan codec `mp4v`; bila pemutar bawaan Windows tidak mendukungnya, buka dengan VLC.

## 8. Jalankan matriks 2 × 2 (44 eksperimen)

Empat kombinasi:

1. Frame Differencing + Centroid
2. Frame Differencing + Lucas–Kanade
3. MOG2 + Centroid
4. MOG2 + Lucas–Kanade

Jalankan:

```bash
python -m src.run_matrix
```

Ini memproses 11 video × 4 kombinasi = **44 run**. Proses bisa memerlukan waktu dan ruang penyimpanan yang cukup besar karena setiap run menyimpan video hasil. Untuk uji awal pada satu video:

```bash
python -m src.run_matrix --limit 1
```

Secara default, matriks menyimpan CSV dan ringkasan tanpa 44 file video agar tidak memenuhi disk. Gunakan `--save-videos` bila memang ingin menyimpan seluruh video hasil.

## 9. Membuat ground truth

Program tidak dapat menghitung Precision, Recall, F1, atau position error secara valid tanpa bounding box acuan yang dibuat manusia. Untuk membantu anotasi, jalankan alat GUI berikut pada terminal desktop (bukan terminal tanpa tampilan):

```bash
python tools/annotate_video.py --video dataset/raw/IMG_2031.MOV
```

Alat mengambil sampel sekitar 2 frame/detik dan membuka jendela anotasi.

Kontrol:

- Tekan `1` sampai `9` untuk memilih ID orang.
- Klik-drag mouse mengelilingi tubuh orang untuk membuat bounding box.
- `n` atau `space`: frame berikutnya.
- `p`: frame sebelumnya.
- `u`: hapus anotasi terakhir pada frame aktif.
- `e`: tandai frame aktif sebagai frame tanpa manusia (penting untuk menghitung false positive pada frame kosong).
- `s`: simpan dan keluar.
- `q`: keluar dan menyimpan anotasi yang sudah dibuat.

Output default: `dataset/annotations/<nama_video>.csv` dan gambar sampel pada `dataset/annotations/frames/<nama_video>/`.

Format CSV:

```csv
frame,time_sec,object_id,xmin,ymin,xmax,ymax,image_file
0,0.0,1,100,70,250,500,frame_000000.jpg
15,0.5,1,115,70,265,500,frame_000015.jpg
```

**Penting:** koordinat anotasi dibuat pada frame proses yang sudah di-resize ke lebar maksimum 960 piksel. Kolom `frame` harus dipertahankan karena menjadi kunci pencocokan dengan `detections.csv` dan `tracking.csv`. Untuk dua orang, gunakan ID berbeda dan konsisten (contoh 1 dan 2) di seluruh frame.

## 10. Evaluasi terhadap ground truth

Setelah anotasi dibuat dan salah satu run selesai:

```bash
python -m src.evaluate --run-dir results/IMG_2031_mog2_centroid --gt dataset/annotations/IMG_2031.csv --iou 0.5
```

Output `ground_truth_metrics.csv` berisi:

- TP, FP, FN
- Precision, Recall, F1-score
- Mean IoU
- Mean position error (piksel)
- ID switches (perubahan ID tracker yang cocok terhadap satu ID ground truth)

Evaluasi ini dilakukan pada frame yang dianotasi saja; prediksi pada frame tanpa anotasi tidak dihitung sebagai false positive. Untuk frame sampel yang memang tidak memiliki manusia, tekan `e` agar frame tersebut tetap tercatat sebagai frame kosong. Laporkan jumlah dan frekuensi sampel anotasi pada metodologi. IoU threshold 0.5 adalah nilai awal dan perlu disebutkan di laporan.

## 11. Grafik trajectory dan kecepatan

```bash
python -m src.plot_results --run-dir results/IMG_2031_mog2_centroid
```

Grafik tersimpan pada `graphs/trajectory.png` dan `graphs/speed_over_time.png`.

## 12. Catatan metodologis untuk dataset kelompok

- `ListVideo.txt` memberikan urutan skenario, tetapi tidak mencantumkan nama file untuk setiap skenario. `dataset/video_manifest.csv` berisi pemetaan awal berdasarkan urutan nama/rekaman dan **perlu dikonfirmasi oleh anggota yang merekam**.
- Video asli menggunakan 1920×1080 HEVC. Sepuluh video sekitar 59.94/60 FPS dan satu video 30 FPS. Program melakukan sampling waktu mendekati 30 FPS dan resize ke lebar 960 untuk pemrosesan.
- Kamera dianggap statis selama satu video. Jika kamera bergerak, perubahan background dapat mendominasi mask.
- Video gelap/terang sangat ekstrem dapat membuat perubahan cahaya seluruh frame terdeteksi sebagai gerakan. Peristiwa ini perlu dianalisis sebagai kegagalan/robustness case, bukan disembunyikan.
- Pada video dua orang, kontur dua tubuh bisa menyatu ketika saling berdekatan. Centroid tracker dan Lucas–Kanade klasik dapat mengalami ID switch. Catat ini sebagai keterbatasan metode.
- `Lucas–Kanade` pada project ini menggunakan sparse optical flow untuk memprediksi perpindahan fitur dan deteksi foreground saat tersedia untuk koreksi bounding box. Ini bukan person re-identification dan bukan deep-learning tracker.
- Hasil `FPS` dibedakan menjadi `algorithm_processing_fps` (waktu detector + tracker) dan `end_to_end_fps` (termasuk decoding, resize, dan penyimpanan output). Gunakan definisi yang sama pada laporan.

## 13. Troubleshooting

**Video MOV tidak dapat dibuka**

Coba uji:

```bash
python -c "import cv2; c=cv2.VideoCapture('dataset/raw/IMG_2031.MOV'); print(c.isOpened(), c.get(cv2.CAP_PROP_FPS)); c.release()"
```

Jika `False`, install build OpenCV yang menyertakan FFmpeg atau konversi salinan ke H.264:

```bash
ffmpeg -i dataset/raw/IMG_2031.MOV -c:v libx264 -crf 18 -preset medium -an dataset/raw/IMG_2031_converted.mp4
```

**Terlalu banyak bounding box**

Naikkan `--min-area`, naikkan threshold Frame Differencing (`--threshold`), atau sesuaikan `--var-threshold` MOG2. Uji dengan video yang sama dan catat setiap perubahan parameter.

**Manusia tidak terdeteksi**

Turunkan `--min-area`, turunkan threshold (Frame Differencing), atau turunkan `--var-threshold` (MOG2). Periksa mask melalui opsi `--save-mask`.

**ID sering tertukar**

Naikkan/turunkan `--max-distance` melalui eksperimen terkontrol. Tracker centroid berbasis jarak saja memang rentan pada crossing/occlusion; dokumentasikan ID switch sebagai hasil, bukan menghapusnya dari data.
