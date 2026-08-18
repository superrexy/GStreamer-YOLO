# Implementation Plan: main.py — YOLO Inference via RTSP (TCP Low Latency, GStreamer)

## Overview

Membuat satu file `main.py` yang sederhana: membaca stream RTSP dari kamera,
memproses tiap frame dengan model YOLO (Ultralytics), lalu menampilkan hasil
deteksi (bounding box + label) secara real-time. Pipeline decoding memakai
**GStreamer** melalui backend `cv2.CAP_GSTREAMER` dari OpenCV, dengan protokol
**TCP (RTSP over TCP / interleaved)** dan konfigurasi **low-latency**
(`latency=0`, `drop=1`) agar delay sekecil mungkin dan tidak ada frame yang
menumpuk.

## Architecture Decisions

- **Single file `main.py`** — sesuai permintaan "sederhana saja": konstanta di
  atas, satu fungsi helper `build_gstreamer_pipeline(url)`, lalu `main()`.
- **GStreamer pipeline template** (TCP low latency):

  ```
  rtspsrc location={url} latency=0 protocols=tcp !
  rtpjitterbuffer latency=0 ! rtph264depay ! h264parse ! avdec_h264 !
  videoconvert ! video/x-raw,format=BGR ! appsink drop=1 max-buffers=1
  ```

  - `protocols=tcp` → transport RTSP over TCP: stabil, tidak ada packet loss
    UDP, cocok untuk jaringan yang tidak ramah UDP.
  - `latency=0` di `rtspsrc` + `rtpjitterbuffer` → meminimalkan buffering.
  - `appsink drop=1 max-buffers=1` → selalu ambil frame terbaru; pipeline
    tidak pernah menunggu frame basi (latency rendah saat inferensi lambat).
  - `videoconvert ! video/x-raw,format=BGR` → output kompatibel OpenCV.
- **YOLO via Ultralytics** — `YOLO("yolov8n.pt")` (nano = cepat, ringan).
  Anotasi cukup pakai `results[0].plot()` (sudah termasuk box + label).
- **CLI minimal** — `argparse` hanya untuk `--rtsp`, `--model`, `--conf`.
  Nilai default cukup di konstanta agar tetap simpel.
- **Display** — `cv2.imshow` + `cv2.waitKey(1)`; tekan `q` / `ESC` untuk keluar.

## Task List

### Phase 1: Skeleton pipeline GStreamer
- [ ] Task 1: Tulis `main.py` — konstanta (RTSP_URL, GST_TEMPLATE) dan fungsi
      `build_gstreamer_pipeline(url)` yang merender template di atas.
- [ ] Task 2: Buka `cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)`, cek
      `cap.isOpened()`, lalu loop `cap.read()` + print FPS + `cv2.imshow`.
      Keluar bersih (release + destroyAllWindows).
- [ ] Acceptance: script berjalan, menampilkan video mentah dari RTSP tanpa
      inferensi, FPS tercetak di terminal.

### Checkpoint: Pipeline GStreamer
- [ ] Video RTSP tampil lancar di jendela (TCP, latency rendah).

### Phase 2: Inferensi YOLO
- [ ] Task 3: Load model `YOLO(args.model)` sekali di awal (bukan per frame).
- [ ] Task 4: Di dalam loop — `results = model(frame, conf=args.conf)`, tampilkan
      `results[0].plot()` via `imshow`, beri label "YOLO RTSP".
- [ ] Acceptance: bounding box + label kelas tampil real-time di atas video.

### Checkpoint: Inferensi
- [ ] Deteksi berjalan real-time, `q`/`ESC` menghentikan program dengan rapi.

### Phase 3: Ketahanan
- [ ] Task 5: Tangani `cap.read()` gagal — coba reconnect (buka ulang) beberapa
      kali; beri pesan error yang jelas jika RTSP tidak bisa diakses.
- [ ] Acceptance: kamera mati/stream terputus → program tidak crash, mencoba
      reconnect, lalu lanjut/lapor error.

### Checkpoint: Complete
- [ ] Semua acceptance criteria terpenuhi
- [ ] Siap direview

## Files

- `main.py` — satu-satunya file yang diubah (sekitar 60–80 baris).
- Tidak ada file lain yang disentuh.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Wheel `opencv-python` dari PyPI bisa jadi **tanpa backend GStreamer** (`CAP_GSTREAMER` tidak tersedia) | High — pipeline tidak akan terbuka | Cek `cv2.getBuildInformation()` saat runtime; jika tanpa GStreamer, fallback: pakai OpenCV sistem (Homebrew `opencv` yang di-build dengan GStreamer) atau ganti ke `CAP_FFMPEG` + URL polos (tetap bisa, tapi bukan lewat GStreamer) |
| Kamera tidak memakai codec H.264 (mis. MJPEG) | Medium — pipeline gagal decode | Catatan di kode: ganti `rtph264depay ! h264parse ! avdec_h264` → `rtpjpegdepay ! jpegdec`; atau deteksi otomatis via `caps` di `rtspsrc` |
| Kredensial RTSP (user:pass) terlanjur di-commit | Medium | Gunakan placeholder di konstanta + `--rtsp` via CLI/argumen, jangan hardcode secret |
| Jaringan tidak stabil → stream putus | Low | Task 5: reconnect + pesan error jelas |

## Open Questions

- URL RTSP default: pakai placeholder `rtsp://user:pass@host:554/stream` di
  konstanta, atau wajib lewat `--rtsp`? (default: placeholder + wajib argumen)
- Model: `yolov8n.pt` cukup, atau ingin yang lebih akurat (mis. `yolov8s.pt`)?
- Perlu mode headless (tanpa jendela, mis. simpan output / hanya hitung FPS)
  untuk server tanpa display?
