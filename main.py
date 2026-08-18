"""YOLO inference over RTSP via GStreamer (TCP low latency, HW codec auto).

Mengikuti pola RTSPReader dari:
https://medium.com/@prakashash18/running-yolo26-with-rtsp-cameras-on-nvidia-jetson-orin-nano-gstreamer-streamlit-guide-9da6eb6a0296

- GStreamer digerakkan langsung lewat PyGObject (gi.repository.Gst),
  BUKAN cv2.VideoCapture (jadi tidak butuh backend GStreamer/FFMPEG
  dari OpenCV).
- Pipeline: RTSP over TCP (protocols=tcp), latency=0, appsink drop=1
  max-buffers=1 -> selalu ambil frame terbaru (low latency).
- Hardware codec + device inferensi dipilih OTOMATIS dengan prioritas:
    1. CUDA / JETSON  -> nvv4l2decoder (hw decode) / nvdec, device=cuda
    2. Apple MPS      -> vtdec (VideoToolbox hw decode), device=mps
    3. CPU            -> avdec_h264 (software decode), device=cpu
- YOLO (Ultralytics) diproses per frame, hasil ditampilkan via cv2.imshow.
- Tekan q / ESC untuk keluar.

Usage:
    uv run python main.py --rtsp rtsp://user:pass@host:554/stream
    uv run python main.py --rtsp rtsp://... --device cpu   # paksa CPU
    uv run python main.py --rtsp rtsp://... --headless     # tanpa window (server CLI)
    uv run python main.py --rtsp rtsp://... --headless --save-dir ./output --max-duration 30
"""

import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# Bootstrap GStreamer/PyGObject di macOS + Homebrew.
# dyld hanya membaca DYLD_* saat proses diluncurkan, jadi kita re-exec
# diri sendiri dengan env yang benar bila belum di-set.
# ---------------------------------------------------------------------------

def _bootstrap_gst_env() -> None:
    if sys.platform != "darwin":
        return
    if os.environ.get("DYLD_FALLBACK_LIBRARY_PATH") or os.environ.get("GI_TYPELIB_PATH"):
        return
    libdir = next(
        (d for d in ("/opt/homebrew/lib", "/usr/local/lib") if os.path.isdir(os.path.join(d, "girepository-1.0"))),
        None,
    )
    if libdir is None:
        return
    os.environ["GI_TYPELIB_PATH"] = os.path.join(libdir, "girepository-1.0")
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = libdir
    # Re-exec dengan argv asli (sys.argv tidak lengkap saat dipanggil via -c).
    os.execv(sys.executable, getattr(sys, "orig_argv", None) or sys.argv)

_bootstrap_gst_env()

import gi  # noqa: E402

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

Gst.init(None)

import argparse  # noqa: E402

import cv2  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

# ---------------------------------------------------------------------------
# Pipeline GStreamer: RTSP over TCP, zero-latency, selalu frame terbaru.
# Bagian decoder/converter dipilih otomatis sesuai hardware (lihat detect_backend).
# ---------------------------------------------------------------------------
GST_PIPELINE_TEMPLATE = (
    "rtspsrc location={url} latency=0 protocols=tcp ! "
    "rtpjitterbuffer latency=0 ! "
    "rtph264depay ! h264parse ! "
    "{decoder} ! "
    "{converter} ! "
    "appsink name=sink drop=1 max-buffers=1"
)

# Konverter umum: ubah output decoder (biasanya NV12) -> BGR untuk OpenCV.
CONVERTER_BGR = "videoconvert ! video/x-raw,format=BGR"
# Konverter Jetson: nvvidconv (GPU) -> RGBA -> videoconvert -> BGR (pola artikel).
CONVERTER_JETSON = "nvvidconv ! video/x-raw,format=RGBA ! videoconvert ! video/x-raw,format=BGR"

DEFAULT_MODEL = "yolov8n.pt"
DEFAULT_CONF = 0.25
READ_TIMEOUT_MS = 2000  # timeout pull-sample sebelum dianggap gagal
RECONNECT_DELAY = 1.0  # detik antara percobaan reconnect


def has_gst_element(name: str) -> bool:
    """True jika elemen GStreamer tersedia di sistem."""
    return Gst.ElementFactory.find(name) is not None


def detect_backend() -> tuple[str, str, str, str]:
    """Pilih (backend, decoder, converter, device) otomatis.

    Prioritas: CUDA/Jetson -> Apple MPS -> CPU.
    """
    # 1. CUDA / JETSON
    if torch.cuda.is_available():
        if has_gst_element("nvv4l2decoder"):  # Jetson (Tegra): hw decode GPU
            return "jetson", "nvv4l2decoder", CONVERTER_JETSON, "cuda:0"
        # Desktop NVIDIA: prefer hw decode nvdec bila ada, else CPU decode.
        decoder = "nvdec" if has_gst_element("nvdec") else "avdec_h264"
        return "cuda", decoder, CONVERTER_BGR, "cuda:0"

    # 2. APPLE SILICON MPS (VideoToolbox hw decode)
    if sys.platform == "darwin" and torch.backends.mps.is_available():
        decoder = "vtdec" if has_gst_element("vtdec") else "avdec_h264"
        return "mps", decoder, CONVERTER_BGR, "mps"

    # 3. CPU (software decode)
    return "cpu", "avdec_h264", CONVERTER_BGR, "cpu"


class RTSPReader:
    """Baca frame RTSP dari pipeline GStreamer via appsink (pola artikel)."""

    def __init__(
        self,
        rtsp_url: str,
        decoder: str = "avdec_h264",
        converter: str = CONVERTER_BGR,
    ):
        pipeline_str = GST_PIPELINE_TEMPLATE.format(url=rtsp_url, decoder=decoder, converter=converter)
        self.pipeline = Gst.parse_launch(pipeline_str)
        self.appsink = self.pipeline.get_by_name("sink")
        self.pipeline.set_state(Gst.State.PLAYING)

    def read(self):
        """Return (True, frame BGR numpy) atau (False, None) bila gagal/timeout."""
        # try-pull-sample dalam nanodetik. Langsung pull (tanpa guard get_state):
        # saat stream sehat ia memblok hingga frame tersedia; timeout hanya
        # terjadi bila pipeline benar-benar tidak menghasilkan frame.
        sample = self.appsink.emit("try-pull-sample", READ_TIMEOUT_MS * Gst.MSECOND)
        if sample is None:
            return False, None

        buf = sample.get_buffer()
        caps = sample.get_caps()
        structure = caps.get_structure(0)
        height = structure.get_int("height").value
        width = structure.get_int("width").value

        success, mapinfo = buf.map(Gst.MapFlags.READ)
        if not success:
            return False, None
        try:
            frame = np.frombuffer(mapinfo.data, dtype=np.uint8).reshape((height, width, 3))
            return True, frame.copy()
        finally:
            buf.unmap(mapinfo)

    def release(self) -> None:
        self.pipeline.set_state(Gst.State.NULL)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YOLO inference over RTSP (GStreamer, TCP low latency, HW codec auto)"
    )
    parser.add_argument(
        "--rtsp",
        required=True,
        help="URL RTSP kamera, mis. rtsp://user:pass@host:554/stream",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Bobot YOLO (Ultralytics)")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Threshold confidence")
    parser.add_argument(
        "--device",
        default=None,
        help="Paksa device inferensi: auto|cuda:0|mps|cpu (default: auto)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Mode test tanpa window (cocok untuk server CLI non-GUI)",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Simpan frame ber-anotasi ke direktori ini (mis. ./output)",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=30,
        help="Simpan tiap N frame (default 30; hanya dipakai dengan --save-dir)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Berhenti otomatis setelah N frame (0 = tanpa batas)",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=0.0,
        help="Berhenti otomatis setelah N detik (0 = tanpa batas)",
    )
    args = parser.parse_args()

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    if not args.headless and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        print(
            "[WARN] Tidak ada DISPLAY terdeteksi — pakai --headless untuk "
            "mode test tanpa window.",
            file=sys.stderr,
        )

    backend, decoder, converter, device = detect_backend()
    if args.device:
        device = args.device
    print(
        f"[INFO] Backend: {backend} | decoder: {decoder} | "
        f"converter: {converter} | device: {device}"
    )
    print(f"[INFO] Mode: {'headless (tanpa window)' if args.headless else 'window desktop'}")

    model = YOLO(args.model)
    reader = RTSPReader(args.rtsp, decoder=decoder, converter=converter)
    print(
        "[INFO] Stream terbuka. Tekan q / ESC untuk keluar.\n"
        f"[INFO] Pipeline: {GST_PIPELINE_TEMPLATE.format(url=args.rtsp, decoder=decoder, converter=converter)}"
    )

    start_time = time.monotonic()
    frame_count = 0
    detection_count = 0
    fps_frames = 0
    last_fps_print = time.monotonic()

    try:
        while True:
            if args.max_duration > 0 and time.monotonic() - start_time >= args.max_duration:
                print(f"[INFO] Mencapai --max-duration={args.max_duration:g}s. Berhenti.")
                break

            ok, frame = reader.read()
            if not ok:
                print("[WARN] Frame gagal dibaca — reconnect...", file=sys.stderr)
                reader.release()
                time.sleep(RECONNECT_DELAY)
                reader = RTSPReader(args.rtsp, decoder=decoder, converter=converter)
                print("[INFO] Reconnected.")
                frame_count = 0
                detection_count = 0
                fps_frames = 0
                last_fps_print = time.monotonic()
                continue

            frame_count += 1
            results = model(frame, conf=args.conf, verbose=False, device=device)
            annotated = results[0].plot()
            num_dets = len(results[0].boxes)
            detection_count += num_dets

            now = time.monotonic()
            fps_frames += 1
            if now - last_fps_print >= 1.0:
                fps = fps_frames / (now - last_fps_print)
                print(
                    f"[INFO] FPS: {fps:.1f} | frame #{frame_count} | "
                    f"deteksi: {num_dets} (total {detection_count})"
                )
                fps_frames = 0
                last_fps_print = now

            if args.save_dir and frame_count % args.save_interval == 0:
                path = os.path.join(args.save_dir, f"frame_{frame_count:06d}.jpg")
                cv2.imwrite(path, annotated)
                print(f"[INFO] Tersimpan: {path}")

            if args.headless:
                if args.max_frames > 0 and frame_count >= args.max_frames:
                    print(f"[INFO] Mencapai --max-frames={args.max_frames}. Berhenti.")
                    break
                continue

            cv2.imshow("YOLO RTSP", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q atau ESC
                break
            if args.max_frames > 0 and frame_count >= args.max_frames:
                print(f"[INFO] Mencapai --max-frames={args.max_frames}. Berhenti.")
                break
    except KeyboardInterrupt:
        print("\n[INFO] Dihentikan.")
    finally:
        reader.release()
        if not args.headless:
            cv2.destroyAllWindows()

    print(f"[INFO] Selesai: {frame_count} frame diproses, {detection_count} deteksi.")


if __name__ == "__main__":
    main()
