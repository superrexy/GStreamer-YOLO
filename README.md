# GStreamer-YOLO

Inferensi **YOLO (Ultralytics)** secara real-time dari kamera **RTSP** menggunakan
**GStreamer** dengan protokol **TCP low-latency** (`latency=0`, `appsink drop=1`
selalu mengambil frame terbaru).

- GStreamer digerakkan langsung via **PyGObject** (`gi.repository.Gst`) —
  tidak bergantung pada backend GStreamer/FFMPEG bawaan OpenCV.
- Hardware codec + device inferensi dipilih **otomatis**:
  **CUDA/Jetson → Apple Silicon MPS → CPU**.

## Fitur

- Pipeline RTSP over TCP low-latency (stabil, minim delay).
- Deteksi hardware otomatis: `nvv4l2decoder`/`nvdec` (NVIDIA), `vtdec` (Apple), `avdec_h264` (CPU).
- Reconnect otomatis bila stream terputus (tidak crash).
- CLI sederhana: `--rtsp`, `--model`, `--conf`, `--device`.
- Mode **headless** (tanpa window) untuk server CLI non-GUI, dengan opsi
  simpan frame dan berhenti otomatis.
- Menampilkan hasil deteksi (bounding box + label) via OpenCV; tekan `q` / `ESC` untuk keluar.

## Persyaratan

- **Python ≥ 3.13** (sesuai `pyproject.toml`)
- **uv** (package manager & Python manager) — [install uv](https://docs.astral.sh/uv/getting-started/installation/)
- **GStreamer 1.0 + plugin** (per OS, lihat di bawah)
- **GObject Introspection (girepository)** + typelib `Gst-1.0` (dipakai PyGObject)

---

## Instalasi

### 1. Python & uv

```bash
# install uv (macOS / Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh
```

`uv` bisa otomatis mengunduh Python yang dibutuhkan bila versi sistem tidak
memenuhi (≥ 3.13). Pastikan `uv` ada di PATH, lalu lanjutkan ke instalasi
dependensi sistem di bawah.

### 2. Dependensi sistem (GStreamer + GI)

#### Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y \
  python3 python3-venv python3-dev build-essential pkg-config \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly gstreamer1.0-libav \
  gobject-introspection libgirepository-2.0-dev gir1.2-gstreamer-1.0 \
  libcairo2-dev \
  ffmpeg
```

> **Penting (Ubuntu ≥ 24.04 / Debian ≥ 13)**: paketnya **`libgirepository-2.0-dev`**
> (bukan `libgirepository1.0-dev`). `pygobject` ≥ 3.52 memakai API
> `girepository-2.0` (GLib ≥ 2.80); tanpa paket ini meson gagal dengan
> `ERROR: Dependency 'girepository-2.0' is required but not found`.
>
> `libcairo2-dev` wajib: `pycairo` (dependensi `pygobject`) tidak punya wheel
> Linux — selalu dibangun dari source, dan butuh `cairo.pc` + header dari paket ini.

> **Catatan Ubuntu 24.04**: default Python-nya 3.12 (< 3.13). Gunakan `uv`
> (yang otomatis memakai Python 3.13) atau pasang Python 3.13 via
> [deadsnakes PPA](https://launchpad.net/~deadsnakes/+archive/ubuntu/ppa).

#### NVIDIA Jetson (JetPack/L4T)

GStreamer + `nvv4l2decoder` sudah tersedia di JetPack. Cukup tambahkan binding GI:

```bash
sudo apt install -y \
  python3-venv python3-dev build-essential pkg-config \
  gobject-introspection libgirepository-2.0-dev gir1.2-gstreamer-1.0 \
  libcairo2-dev \
  ffmpeg
```

> Di JetPack berbasis Ubuntu ≥ 24.04, paket GI-nya `libgirepository-2.0-dev`.
> Untuk JetPack lama (Ubuntu 20.04/22.04) yang GLib-nya < 2.80, lihat catatan
> "Ubuntu versi lama" di bawah.

Program akan otomatis memakai `nvv4l2decoder` + `nvvidconv` + `device=cuda:0`
begitu dijalankan di Jetson.

#### Fedora

```bash
sudo dnf install -y \
  gcc pkg-config python3-devel \
  gstreamer1-devel gstreamer1-plugins-base gstreamer1-plugins-good \
  gstreamer1-plugins-bad gstreamer1-plugins-ugly gstreamer1-libav \
  gobject-introspection-devel
```

#### Arch Linux

```bash
sudo pacman -S --needed \
  gstreamer gst-plugins-base gst-plugins-good gst-plugins-bad \
  gst-plugins-ugly gst-libav gobject-introspection pkgconf python
```

#### macOS (Homebrew)

```bash
brew install \
  gstreamer gst-plugins-base gst-plugins-good gst-plugins-bad \
  gst-plugins-ugly gobject-introspection ffmpeg
```

> `main.py` otomatis mendeteksi Homebrew (`/opt/homebrew/lib` untuk Apple
> Silicon, `/usr/local/lib` untuk Intel) dan mengatur
> `DYLD_FALLBACK_LIBRARY_PATH` + `GI_TYPELIB_PATH` sendiri — tidak perlu
> export manual.

### 3. Dependensi Python

```bash
# dari direktori proyek ini
uv sync
```

Ini membuat virtualenv dan memasang `opencv-python`, `pygobject`, `ultralytics`
(sesuai `pyproject.toml`).

> **PyGObject dibangun dari source** bila tidak ada wheel: pastikan
> `gcc`/`pkg-config` dan `libgirepository` terpasang (sudah ada dari langkah 2).

---

## Menjalankan

```bash
uv run python main.py --rtsp "rtsp://user:pass@host:554/stream"
```

Contoh (kamera Hikvision):

```bash
uv run python main.py --rtsp "rtsp://admin:bga%401310@172.29.8.19:554/Streaming/Channels/101"
```

> `%40` di URL adalah URL-encoded untuk karakter `@` pada password.
> Encode juga karakter khusus lain bila ada (`#` → `%23`, `:` → `%3A`, dst).

### Opsi CLI

| Opsi | Default | Keterangan |
|------|---------|------------|
| `--rtsp URL` | (wajib) | URL RTSP kamera |
| `--model PATH` | `yolov8n.pt` | Bobot YOLO (Ultralytics) |
| `--conf FLOAT` | `0.25` | Threshold confidence |
| `--device DEV` | `auto` | Paksa device inferensi: `cuda:0` / `mps` / `cpu` |
| `--headless` | off | Mode test **tanpa window** (untuk server CLI non-GUI) |
| `--save-dir DIR` | — | Simpan frame ber-anotasi ke direktori (mis. `./output`) |
| `--save-interval N` | `30` | Simpan tiap N frame (dipakai bersama `--save-dir`) |
| `--max-frames N` | `0` | Berhenti otomatis setelah N frame (`0` = tanpa batas) |
| `--max-duration DETIK` | `0` | Berhenti otomatis setelah N detik (`0` = tanpa batas) |

Tekan `q` atau `ESC` untuk keluar (mode window); `Ctrl+C` juga aman.
FPS + jumlah deteksi dicetak tiap detik.

### Mode Desktop (window)

```bash
# Tampilan langsung dengan bounding box
uv run python main.py --rtsp "rtsp://user:pass@host:554/stream"

# Paksa device CPU (menyingkirkan faktor hardware codec)
uv run python main.py --rtsp "rtsp://..." --device cpu

# Berhenti otomatis setelah 100 frame
uv run python main.py --rtsp "rtsp://..." --max-frames 100
```

### Mode Headless (server CLI non-GUI)

Cocok untuk Ubuntu server tanpa desktop. Tidak memanggil `imshow` sama sekali,
tetap mencetak FPS + jumlah deteksi, dan bisa menyimpan frame ber-anotasi.

```bash
# Test 30 detik, simpan frame ber-anotasi tiap 30 frame
uv run python main.py --rtsp "rtsp://user:pass@host:554/stream" \
  --headless --save-dir ./output --save-interval 30 --max-duration 30

# Test 100 frame saja (verifikasi deteksi berfungsi)
uv run python main.py --rtsp "rtsp://..." --headless --max-frames 100

# Benchmark FPS di server
uv run python main.py --rtsp "rtsp://..." --headless --max-duration 60
```

Contoh output headless:

```
[INFO] Backend: mps | decoder: vtdec | converter: videoconvert ! video/x-raw,format=BGR | device: mps
[INFO] Mode: headless (tanpa window)
[INFO] Stream terbuka. Tekan q / ESC untuk keluar.
[INFO] FPS: 24.9 | frame #54 | deteksi: 0 (total 0)
[INFO] Tersimpan: ./output/frame_000030.jpg
[INFO] Mencapai --max-duration=30s. Berhenti.
[INFO] Selesai: 761 frame diproses, 5 deteksi.
```

> Jika dijalankan di Linux tanpa `DISPLAY` dan tanpa `--headless`, program
> menampilkan peringatan agar memakai `--headless` (mencegah crash `imshow`).

---

## Deteksi Hardware Otomatis

| Prioritas | Kondisi | Decoder GStreamer | Konverter | Device YOLO |
|---|---|---|---|---|
| 1. Jetson | `torch.cuda` + `nvv4l2decoder` | `nvv4l2decoder` | `nvvidconv → RGBA → videoconvert → BGR` | `cuda:0` |
| 1b. CUDA | `torch.cuda` | `nvdec` (atau `avdec_h264`) | `videoconvert → BGR` | `cuda:0` |
| 2. Apple MPS | macOS + MPS | `vtdec` (VideoToolbox) | `videoconvert → BGR` | `mps` |
| 3. CPU | fallback | `avdec_h264` | `videoconvert → BGR` | `cpu` |

Saat startup dicetak informasi yang dipilih, mis.:

```
[INFO] Backend: mps | decoder: vtdec | converter: videoconvert ! video/x-raw,format=BGR | device: mps
```

---

## Verifikasi Cepat (opsional)

Cek dulu apakah stream RTSP dapat diakses (sebelum menjalankan program):

```bash
ffprobe "rtsp://user:pass@host:554/stream"
```

Jika `ffprobe` gagal, masalahnya di kamera/jaringan — bukan di `main.py`.

Cek elemen GStreamer yang tersedia:

```bash
gst-inspect-1.0 vtdec      # Apple
gst-inspect-1.0 nvv4l2decoder   # Jetson
gst-inspect-1.0 avdec_h264 # software fallback
```

---

## Troubleshooting

**1. `ModuleNotFoundError: No module named 'gi'`**
PyGObject belum terpasang: `uv sync`, atau pastikan
`libgirepository-2.0-dev` / `gobject-introspection` terpasang lalu `uv sync` ulang.

**1b. `uv sync` gagal: `ERROR: Dependency 'girepository-2.0' is required but not found`**
Paket dev GI yang salah/terlalu lama. Pasang `libgirepository-2.0-dev`
(Ubuntu ≥ 24.04 / Debian ≥ 13), bukan `libgirepository1.0-dev`:

```bash
sudo apt install -y libgirepository-2.0-dev libcairo2-dev
uv sync
```

Cek dulu apakah pkg-config menemukannya:
```bash
pkg-config --exists girepository-2.0 && echo OK || echo "girepository-2.0 MISSING"
```

> **Ubuntu versi lama (20.04/22.04, GLib < 2.80)**: paket
> `libgirepository-2.0-dev` tidak tersedia. Opsi:
> - Pin `pygobject<3.52` agar tetap memakai API `girepository-1.0`:
>   `uv add "pygobject<3.52"` (lalu `uv sync`),
> - atau upgrade OS/distro ke versi dengan GLib ≥ 2.80.

**2. `AssertionError` / typelib tidak ditemukan (macOS)**
Jalankan lewat `uv run python main.py ...` — bootstrap di `main.py` otomatis
mengatur `GI_TYPELIB_PATH` dan `DYLD_FALLBACK_LIBRARY_PATH` ke Homebrew.
Jika tetap gagal, pastikan `gstreamer` dan `gobject-introspection` terpasang via brew.

**3. Reconnect loop terus-menerus (`[WARN] Frame gagal dibaca`)**
- Cek dengan `ffprobe` apakah stream benar-benar bisa diakses.
- Pastikan password di-URL-encode dengan benar (`@` → `%40`, dst).
- Coba `--device cpu` untuk menyingkirkan faktor hardware codec.
- Beberapa kamera butuh `protocols=tcp` (sudah default di sini).

**4. Kamera MJPEG (bukan H.264)**
Ganti bagian decoder di `GST_PIPELINE_TEMPLATE`:
`rtph264depay ! h264parse ! avdec_h264` → `rtpjpegdepay ! jpegdec`.

**5. Python versi lama (< 3.13) di sistem**
Gunakan `uv` (otomatis memakai Python 3.13+) atau pasang Python 3.13 terpisah
(deadsnakes PPA di Ubuntu / pyenv).

**6. Tidak ada window muncul (headless/server)**
`cv2.imshow` butuh display. Untuk server tanpa GUI, gunakan mode bawaan:
```bash
uv run python main.py --rtsp "rtsp://..." --headless --max-duration 60
```
Alternatif: jalankan dengan Xvfb (`xvfb-run`) bila tetap ingin window virtual.
