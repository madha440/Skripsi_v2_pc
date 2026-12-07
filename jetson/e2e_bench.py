"""Benchmark end-to-end two-stage vs single-stage di Jetson (TensorRT), plus prediksi untuk cek akurasi.

Pipeline per gambar (gambar sudah di memori; baca file dari disk tidak dihitung):
  two-stage : pra-proses -> Stage 1 -> decode+NMS -> mask -> crop 96 px + resize 224 -> Stage 2 (satu batch
              berisi semua sel) -> softmax; kelas = argmax Stage 2, skor = conf Stage 1 x prob Stage 2
  single    : pra-proses -> model -> decode+NMS (agnostik) -> mask; kelas dan skor dari model
Ambang conf = tau fold 0 dari evaluasi PyTorch (compare_c12_s0_perfold.csv): two-stage 0,35, single 0,55.
Membuang deteksi di bawah tau tidak mengubah hasil pada titik operasi itu (NMS hanya menekan oleh skor lebih tinggi).

Fase:
  1. warm-up (20 iterasi)
  2. pengukuran: tiap gambar diulang --reps kali (default 5), median per tahap per gambar
  3. prediksi pertama tiap gambar disimpan dalam format cache compare_architectures (iou mask vs GT, skor, kelas)
  4. sesi kontinu --sustain detik (default 60): FPS, daya, suhu, CPU/GPU dari tegrastats; idle 5 s sebelumnya

Jalankan dari ~/fadhilr_skripsi dengan venv aktif:
  python e2e_bench.py --tag fp16
  python e2e_bench.py --tag fp16 --sustain 600 --only two_stage     # uji termal 10 menit
Engine default: engines/stage1_c12_b1.engine, engines/stage2_c12_dyn.engine, engines/single_c12_b1.engine
(untuk FP32: --s1 ... --s2 ... --single ... --tag fp32).
--backend ort hanya untuk uji skrip di PC/CPU dengan file ONNX.
"""
import argparse
import csv
import json
import pickle
import re
import resource
import statistics as st
import subprocess
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)  # API binding TensorRT 8.5 (masih berfungsi)
warnings.filterwarnings("ignore", category=FutureWarning)

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
NC = 12
IOU_NMS = 0.7
MAX_DET = 300
WIN, S2 = 96, 224


# ----------------------------------------------------------------------------- backend TensorRT
class TRTModel:
    """Engine TensorRT 8.5 dengan API binding; memori GPU lewat libcudart (ctypes), tanpa pycuda."""

    def __init__(self, path):
        import ctypes
        import tensorrt as trt

        self.ct = ctypes
        for name in ("libcudart.so", "/usr/local/cuda/lib64/libcudart.so"):
            try:
                self.rt = ctypes.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise OSError("libcudart.so tidak ditemukan")
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        self.rt.cudaMalloc.argtypes = [ctypes.POINTER(vp), sz]
        self.rt.cudaMemcpyAsync.argtypes = [vp, vp, sz, ctypes.c_int, vp]
        self.rt.cudaStreamCreate.argtypes = [ctypes.POINTER(vp)]
        self.rt.cudaStreamSynchronize.argtypes = [vp]
        self.rt.cudaFree.argtypes = [vp]

        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        assert self.engine is not None, f"gagal memuat {path}"
        self.ctx = self.engine.create_execution_context()
        self.stream = vp()
        self._ok(self.rt.cudaStreamCreate(ctypes.byref(self.stream)), "cudaStreamCreate")
        e = self.engine
        self.inp = [i for i in range(e.num_bindings) if e.binding_is_input(i)]
        # urutan binding di engine bisa berbeda dari ONNX (proto mask bisa muncul sebelum deteksi),
        # jadi output diurutkan menurut nama: output0, output1 (YOLO) atau logits (Stage 2)
        self.out = sorted((i for i in range(e.num_bindings) if not e.binding_is_input(i)),
                          key=lambda i: e.get_binding_name(i))
        self.out_names = [e.get_binding_name(i) for i in self.out]
        assert len(self.inp) == 1
        i0 = self.inp[0]
        shape = tuple(e.get_binding_shape(i0))
        self.dynamic = -1 in shape
        if self.dynamic:
            shape = tuple(e.get_profile_shape(0, i0)[2])
            self.ctx.set_binding_shape(i0, shape)
        self.max_in = shape
        print(f"   engine {Path(path).name}: input {shape}, output {self.out_names}")
        # trt.nptype() memakai np.bool yang sudah dihapus di NumPy >= 1.24, jadi dipetakan sendiri
        np_of = {trt.float32: np.float32, trt.float16: np.float16, trt.int32: np.int32,
                 trt.int8: np.int8, trt.bool: np.bool_}
        self.dtypes = {i: np_of[e.get_binding_dtype(i)] for i in range(e.num_bindings)}
        self.ptr = {}
        for i in range(e.num_bindings):
            shp = tuple(self.ctx.get_binding_shape(i))
            nbytes = int(np.prod(shp)) * np.dtype(self.dtypes[i]).itemsize
            p = vp()
            self._ok(self.rt.cudaMalloc(ctypes.byref(p), nbytes), "cudaMalloc")
            self.ptr[i] = p
        self.bindings = [int(self.ptr[i].value) for i in range(e.num_bindings)]

    def _ok(self, err, what):
        if err != 0:
            raise RuntimeError(f"{what} gagal, kode CUDA {err}")

    def __call__(self, x):
        ct, i0 = self.ct, self.inp[0]
        x = np.ascontiguousarray(x, dtype=self.dtypes[i0])
        if self.dynamic:
            self.ctx.set_binding_shape(i0, x.shape)
        self._ok(self.rt.cudaMemcpyAsync(self.ptr[i0], x.ctypes.data_as(ct.c_void_p), x.nbytes, 1, self.stream), "H2D")
        assert self.ctx.execute_async_v2(self.bindings, self.stream.value)
        outs = []
        for j in self.out:
            y = np.empty(tuple(self.ctx.get_binding_shape(j)), self.dtypes[j])
            self._ok(self.rt.cudaMemcpyAsync(y.ctypes.data_as(ct.c_void_p), self.ptr[j], y.nbytes, 2, self.stream), "D2H")
            outs.append(y)
        self._ok(self.rt.cudaStreamSynchronize(self.stream), "sync")
        return outs

    @property
    def max_batch(self):
        return self.max_in[0]


class ORTModel:
    """Hanya untuk menguji skrip dengan ONNX di CPU."""

    def __init__(self, path):
        import onnxruntime as ort

        self.s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.name = self.s.get_inputs()[0].name
        b = self.s.get_inputs()[0].shape[0]
        self.max_batch = b if isinstance(b, int) else 160

    def __call__(self, x):
        return self.s.run(None, {self.name: np.ascontiguousarray(x, np.float32)})


# ----------------------------------------------------------------------------- pra/pasca-proses
def preprocess(img_rgb):
    assert img_rgb.shape[:2] == (640, 640), "skrip ini mengasumsikan gambar 640x640 (data Chula v8)"
    return (img_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def nms(boxes, scores, thr):
    """NMS serakah, menekan IoU > thr (sama dengan torchvision.ops.nms)."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        r = order[1:]
        w = np.clip(np.minimum(x2[i], x2[r]) - np.maximum(x1[i], x1[r]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[r]) - np.maximum(y1[i], y1[r]), 0, None)
        inter = w * h
        iou = inter / (areas[i] + areas[r] - inter + 1e-9)
        order = r[iou <= thr]
    return np.array(keep, int)


def decode(out0, nc, conf_thr):
    """out0: (1, 4+nc+32, 8400) keluaran YOLO seg (skor kelas sudah sigmoid). NMS agnostik kelas."""
    p = out0[0]
    cs = p[4:4 + nc]
    conf = cs.max(0)
    idx = np.nonzero(conf > conf_thr)[0]
    if idx.size == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int), np.zeros((0, 32), np.float32)
    xywh = p[:4, idx].T
    xyxy = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
    conf_i, cls_i, coef = conf[idx], cs[:, idx].argmax(0), p[4 + nc:, idx].T
    k = nms(xyxy, conf_i, IOU_NMS)[:MAX_DET]
    return xyxy[k], conf_i[k], cls_i[k], coef[k]


def masks_from(coef, proto, boxes, H=640, W=640):
    """Setara ultralytics process_mask_native (logit -> bilinear ke ukuran gambar -> crop box -> > 0),
    tetapi hanya menghitung area box. Proto dipotong dengan margin 1 sel lalu di-resize x4; karena resize
    bilinear setengah-piksel bersifat lokal, piksel di dalam box sama persis dengan resize penuh.
    Keluaran: list (x0, y0, mask_bool) per deteksi, mask hanya seluas box (dibulatkan ke piksel)."""
    n = len(coef)
    out = []
    if n == 0:
        return out
    c, mh, mw = proto.shape
    sx, sy = W / mw, H / mh
    pf = proto.reshape(c, -1)
    for i in range(n):
        x1, y1, x2, y2 = boxes[i]
        bx0, by0 = max(int(np.floor(x1)), 0), max(int(np.floor(y1)), 0)
        bx1, by1 = min(int(np.ceil(x2)), W), min(int(np.ceil(y2)), H)
        if bx1 <= bx0 or by1 <= by0:
            out.append((bx0, by0, np.zeros((0, 0), bool)))
            continue
        a0, a1 = max(int(bx0 // sx) - 1, 0), min(int(np.ceil(bx1 / sx)) + 1, mw)
        b0, b1 = max(int(by0 // sy) - 1, 0), min(int(np.ceil(by1 / sy)) + 1, mh)
        reg = (coef[i] @ proto[:, b0:b1, a0:a1].reshape(c, -1)).reshape(b1 - b0, a1 - a0)
        up = cv2.resize(reg, (int((a1 - a0) * sx), int((b1 - b0) * sy)), interpolation=cv2.INTER_LINEAR)
        ox, oy = int(a0 * sx), int(b0 * sy)
        sub = up[by0 - oy:by1 - oy, bx0 - ox:bx1 - ox]
        xs = np.arange(bx0, bx1, dtype=np.float32)[None, :]
        ys = np.arange(by0, by1, dtype=np.float32)[:, None]
        out.append((bx0, by0, (sub > 0) & (xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2)))
    return out


def masks_full(masks, H=640, W=640):
    """Mask per box -> array penuh (n, H, W); hanya untuk menghitung IoU dengan GT, di luar pengukuran waktu."""
    full = np.zeros((len(masks), H, W), bool)
    for i, (x0, y0, m) in enumerate(masks):
        full[i, y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
    return full


def crops(img_rgb, centers):
    """Setara Stage2Clf.probs: jendela 96 px di pusat box (gambar di-pad nol), resize bilinear ke 224, normalisasi
    ImageNet. Normalisasi dilakukan di 96 px sebelum resize: normalisasi bersifat afin dan bobot bilinear berjumlah 1,
    jadi urutannya bisa ditukar, dengan piksel 5,4 kali lebih sedikit."""
    pad = np.pad(img_rgb, ((WIN, WIN), (WIN, WIN), (0, 0)))
    n = len(centers)
    win = np.empty((n, WIN, WIN, 3), np.uint8)
    for i, (cx, cy) in enumerate(centers):
        x0, y0 = int(round(float(cx))) - WIN // 2 + WIN, int(round(float(cy))) - WIN // 2 + WIN
        win[i] = pad[y0:y0 + WIN, x0:x0 + WIN]
    norm = (win.astype(np.float32) * (1 / 255.0) - MEAN) / STD
    x = np.empty((n, S2, S2, 3), np.float32)
    for i in range(n):
        x[i] = cv2.resize(norm[i], (S2, S2), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def windows(img_rgb, centers):
    """Hanya potong jendela 96 px mentah (float32 0-255, NHWC). Normalisasi dan resize ke 224 dikerjakan di
    dalam engine Stage 2 '_pre' (GPU), lihat jetson/make_stage2_pre_onnx.py."""
    pad = np.pad(img_rgb, ((WIN, WIN), (WIN, WIN), (0, 0)))
    win = np.empty((len(centers), WIN, WIN, 3), np.uint8)
    for i, (cx, cy) in enumerate(centers):
        x0, y0 = int(round(float(cx))) - WIN // 2 + WIN, int(round(float(cy))) - WIN // 2 + WIN
        win[i] = pad[y0:y0 + WIN, x0:x0 + WIN]
    return win.astype(np.float32)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ----------------------------------------------------------------------------- pipeline
def run_two_stage(img, m1, m2, tau, T, s2_pre=True):
    t0 = time.perf_counter()
    x = preprocess(img)
    t1 = time.perf_counter()
    out0, proto = m1(x)
    t2 = time.perf_counter()
    boxes, conf, _, coef = decode(out0, 1, tau)
    t3 = time.perf_counter()
    masks = masks_from(coef, proto[0], boxes)
    t4 = time.perf_counter()
    centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    xc = windows(img, centers) if s2_pre else crops(img, centers)
    t5 = time.perf_counter()
    if len(xc):
        logits = np.concatenate([m2(xc[i:i + m2.max_batch])[0] for i in range(0, len(xc), m2.max_batch)])
        pr = softmax(logits.astype(np.float32))
        cls, score = pr.argmax(1), conf * pr.max(1)
    else:
        cls, score = np.zeros(0, int), conf
    t6 = time.perf_counter()
    T.update(pre=t1 - t0, s1=t2 - t1, nms=t3 - t2, mask=t4 - t3, crop=t5 - t4, s2=t6 - t5, total=t6 - t0)
    return masks, score, cls, conf


def run_single(img, m, tau, T):
    t0 = time.perf_counter()
    x = preprocess(img)
    t1 = time.perf_counter()
    out0, proto = m(x)
    t2 = time.perf_counter()
    boxes, conf, cls, coef = decode(out0, NC, tau)
    t3 = time.perf_counter()
    masks = masks_from(coef, proto[0], boxes)
    t4 = time.perf_counter()
    T.update(pre=t1 - t0, s1=t2 - t1, nms=t3 - t2, mask=t4 - t3, crop=0.0, s2=0.0, total=t4 - t0)
    return masks, conf, cls, conf


# ----------------------------------------------------------------------------- GT dan IoU (format compare_architectures)
def load_gt(lbl, H=640, W=640):
    cls, masks = [], []
    for ln in open(lbl):
        t = ln.split()
        if len(t) < 7:
            continue
        pts = np.array(t[1:], dtype=float).reshape(-1, 2) * np.array([W, H])
        mk = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mk, [np.round(pts).astype(np.int32)], 1)
        cls.append(int(t[0]))
        masks.append(mk)
    return np.array(cls, int), (np.stack(masks) if masks else np.zeros((0, H, W), np.uint8))


def mask_iou(pred, gt):
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)), np.float32)
    p = pred.reshape(len(pred), -1).astype(np.float32)
    g = gt.reshape(len(gt), -1).astype(np.float32)
    inter = p @ g.T
    union = p.sum(1)[:, None] + g.sum(1)[None, :] - inter
    return inter / np.maximum(union, 1)


# ----------------------------------------------------------------------------- tegrastats
SUDO_TEGRA = False  # diisi dari --sudo-tegra
RAIL = re.compile(r"\b([A-Z0-9_]+) (\d+)mW/(\d+)mW")
TEMP = re.compile(r"\b(GPU|CPU)@([\d.]+)C")


class Tegra:
    def __init__(self, path):
        self.path = path
        self.p = None

    def __enter__(self):
        try:
            self.f = open(self.path, "w")
            cmd = ["tegrastats", "--interval", "500"]
            if SUDO_TEGRA:
                cmd = ["sudo", "-n"] + cmd  # butuh 'sudo -v' sebelumnya; tanpa itu sudo -n langsung gagal, tidak menunggu
            self.p = subprocess.Popen(cmd, stdout=self.f, stderr=subprocess.STDOUT)
        except FileNotFoundError:
            self.p = None
        return self

    def __exit__(self, *a):
        if self.p:
            if SUDO_TEGRA:
                # proses milik root. sudo mengabaikan sinyal dari grup proses yang sama dengan perintahnya,
                # jadi yang dihentikan langsung anaknya (tegrastats); sudo lalu ikut keluar
                subprocess.run(["sudo", "-n", "pkill", "-TERM", "-P", str(self.p.pid)], capture_output=True)
            else:
                self.p.terminate()
            try:
                self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                print("   [peringatan] tegrastats tidak berhenti dalam 10 s")
            self.f.close()


def parse_tegra(path):
    tot, gpu_mw, temps, cpu_util, gpu_util, ram = [], [], {"GPU": [], "CPU": []}, [], [], []
    if not Path(path).exists():
        return {}
    for ln in open(path, errors="ignore"):
        rails = {k: int(c) for k, c, _ in RAIL.findall(ln)}
        if rails:
            tot.append(sum(rails.values()))
            gpu_mw.append(rails.get("GPU", 0))
        for k, v in TEMP.findall(ln):
            temps[k].append(float(v))
        m = re.search(r"CPU \[([^\]]*)\]", ln)
        if m:
            u = [int(x.split("%")[0]) for x in m.group(1).split(",") if "%" in x]
            if u:
                cpu_util.append(st.mean(u))
        m = re.search(r"GR3D_FREQ (\d+)%", ln)
        if m:
            gpu_util.append(int(m.group(1)))
        m = re.search(r"RAM (\d+)/", ln)
        if m:
            ram.append(int(m.group(1)))

    def avg(v):
        return round(st.mean(v), 2) if v else None

    return {"n_sampel": len(tot), "daya_total_mW_rata": avg(tot), "daya_GPU_mW_rata": avg(gpu_mw),
            "suhu_GPU_C_rata": avg(temps["GPU"]), "suhu_GPU_C_maks": max(temps["GPU"]) if temps["GPU"] else None,
            "suhu_CPU_C_rata": avg(temps["CPU"]), "suhu_CPU_C_maks": max(temps["CPU"]) if temps["CPU"] else None,
            "CPU_util_pct_rata": avg(cpu_util), "GPU_util_pct_rata": avg(gpu_util),
            "RAM_MB_rata": avg(ram), "RAM_MB_maks": max(ram) if ram else None}


# ----------------------------------------------------------------------------- sensor langsung (tanpa sudo)
class Sensors:
    """Baca daya INA3221 (tegangan x arus per rail) dan beban GPU langsung dari sysfs, tiap --interval detik.
    tegrastats tanpa sudo tidak menampilkan daya dan GR3D_FREQ, jadi dua besaran itu diambil dari sini."""

    def __init__(self, interval=0.1):
        import glob
        import threading

        self.interval, self.threading = interval, threading
        self.rails = []  # (label, path_mV, path_mA)
        for hw in sorted(glob.glob("/sys/bus/i2c/drivers/ina3221*/*/hwmon/hwmon*")):
            for k in range(1, 5):
                lab, v, c = (Path(hw, f"in{k}_label"), Path(hw, f"in{k}_input"), Path(hw, f"curr{k}_input"))
                if lab.exists() and v.exists() and c.exists():
                    try:
                        name = lab.read_text().strip()
                        int(v.read_text()), int(c.read_text())
                        self.rails.append((name, v, c))
                    except (OSError, ValueError):
                        pass
        self.gpu_load = next((Path(q) for q in ("/sys/devices/gpu.0/load", "/sys/devices/platform/gpu.0/load",
                                                 "/sys/devices/17000000.gv11b/load") if Path(q).exists()), None)

    def describe(self):
        return f"rail daya: {[r[0] for r in self.rails] or 'TIDAK TERBACA'} | beban GPU: {self.gpu_load or 'TIDAK TERBACA'}"

    def _loop(self):
        while not self.stop.is_set():
            rec = {}
            for name, v, c in self.rails:
                try:
                    rec[name] = int(v.read_text()) * int(c.read_text()) / 1000.0  # mV x mA / 1000 = mW
                except (OSError, ValueError):
                    pass
            if self.gpu_load:
                try:
                    rec["_gpu_load_pct"] = int(self.gpu_load.read_text()) / 10.0
                except (OSError, ValueError):
                    pass
            mem_avail_mb()
            self.samples.append(rec)
            self.stop.wait(self.interval)

    def __enter__(self):
        self.samples, self.stop = [], self.threading.Event()
        self.t = self.threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.t.join()

    def summary(self):
        if not self.samples:
            return {}
        out = {"n_sampel_sensor": len(self.samples)}
        names = [r[0] for r in self.rails]
        tot = [sum(rec.get(n, 0.0) for n in names) for rec in self.samples if any(n in rec for n in names)]
        if tot:
            out["daya_total_mW_rata"] = round(st.mean(tot), 1)
            out["daya_total_mW_maks"] = round(max(tot), 1)
        for n in names:
            v = [rec[n] for rec in self.samples if n in rec]
            if v:
                out[f"daya_{n}_mW_rata"] = round(st.mean(v), 1)
        g = [rec["_gpu_load_pct"] for rec in self.samples if "_gpu_load_pct" in rec]
        if g:
            out["GPU_load_pct_rata"] = round(st.mean(g), 1)
        return out


# ----------------------------------------------------------------------------- memori sistem
MEM = {"awal": None, "min": None}


def mem_avail_mb():
    """MemAvailable dari /proc/meminfo (MB). Di Jetson CPU dan GPU berbagi RAM, dan alokasi CUDA tidak masuk RSS,
    jadi pemakaian memori proses diukur sebagai penurunan MemAvailable sistem sejak proses mulai."""
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                v = int(ln.split()[1]) / 1024.0
                if MEM["min"] is None or v < MEM["min"]:
                    MEM["min"] = v
                return v
    except OSError:
        pass
    return None


# ----------------------------------------------------------------------------- utama
def pct(v, q):
    return float(np.percentile(np.asarray(v), q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="testset_fold0")
    ap.add_argument("--tag", default="fp16")
    ap.add_argument("--s1", default="engines/stage1_c12_b1.engine")
    ap.add_argument("--s2", default=None,
                    help="default: engines/stage2_c12_pre_dyn.engine, atau engines/stage2_c12_dyn.engine dengan --s2-cpu")
    ap.add_argument("--s2-cpu", action="store_true",
                    help="normalisasi dan resize crop di CPU (engine Stage 2 tanpa pra-proses); default: di GPU")
    ap.add_argument("--single", default="engines/single_c12_b1.engine")
    ap.add_argument("--tau-two", type=float, default=0.35)
    ap.add_argument("--tau-single", type=float, default=0.55)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--sustain", type=float, default=60.0)
    ap.add_argument("--idle", type=float, default=30.0, help="detik idle sebelum sesi kontinu (baseline daya)")
    ap.add_argument("--only", choices=["two_stage", "single_stage"])
    ap.add_argument("--backend", choices=["trt", "ort"], default="trt")
    ap.add_argument("--sudo-tegra", action="store_true",
                    help="jalankan tegrastats lewat 'sudo -n' supaya rail daya INA3221 terbaca (jalankan 'sudo -v' dulu)")
    a = ap.parse_args()
    global SUDO_TEGRA
    SUDO_TEGRA = a.sudo_tegra
    if a.sudo_tegra and a.only is None:
        r = subprocess.run(["sudo", "-n", "true"], capture_output=True)
        if r.returncode != 0:
            raise SystemExit("--sudo-tegra: jalankan 'sudo -v' dulu (masukkan password), lalu ulangi perintah ini")
    if a.s2 is None:
        a.s2 = "engines/stage2_c12_dyn.engine" if a.s2_cpu else "engines/stage2_c12_pre_dyn.engine"

    if a.only is None:
        # tiap arsitektur di proses terpisah, supaya RSS dan memori GPU tidak tercampur
        import sys
        out = Path("results/e2e") / a.tag
        (out / "ringkasan.json").unlink(missing_ok=True)
        for arch in ("two_stage", "single_stage"):
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--only", arch], check=True)
        return

    MEM["awal"] = mem_avail_mb()  # sebelum engine dan konteks CUDA dimuat
    Model = TRTModel if a.backend == "trt" else ORTModel
    out = Path("results/e2e") / a.tag
    out.mkdir(parents=True, exist_ok=True)
    imgs = sorted(Path(a.data, "images").glob("*.jpg"))
    assert imgs, f"tidak ada gambar di {a.data}/images"
    data = [(p.name, cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)) for p in imgs]
    print(f"{len(data)} gambar dimuat ke memori | tag {a.tag} | backend {a.backend}")

    archs = [x for x in ("two_stage", "single_stage") if a.only in (None, x)]
    summary = {"tag": a.tag, "backend": a.backend, "n_gambar": len(data), "reps": a.reps,
               "tau": {"two_stage": a.tau_two, "single_stage": a.tau_single},
               "praproses_stage2": "CPU" if a.s2_cpu else "GPU (di dalam engine)", "engine": {"s1": a.s1, "s2": a.s2,
               "single": a.single}, "arsitektur": {}}
    for arch in archs:
        print(f"\n== {arch}")
        if arch == "two_stage":
            m1, m2 = Model(a.s1), Model(a.s2)
            run = lambda img, T: run_two_stage(img, m1, m2, a.tau_two, T, not a.s2_cpu)  # noqa: E731
        else:
            m = Model(a.single)
            run = lambda img, T: run_single(img, m, a.tau_single, T)  # noqa: E731

        T = {}
        for i in range(a.warmup):
            run(data[i % len(data)][1], T)

        rows, preds = [], []
        for name, img in data:
            reps = []
            for r in range(a.reps):
                T = {}
                masks, score, cls, conf = run(img, T)
                reps.append(dict(T))
                if r == 0:
                    gt_cls, gt_m = load_gt(Path(a.data, "labels", Path(name).stem + ".txt"))
                    preds.append({"name": name, "iou": mask_iou(masks_full(masks), gt_m).astype(np.float16),
                                  "score": score.astype(np.float32), "cls": cls.astype(int),
                                  "conf": conf.astype(np.float32), "gt_cls": gt_cls})
                    n_det = len(score)
            mem_avail_mb()
            row = {"gambar": name, "n_det": n_det}
            for k in reps[0]:
                row[f"{k}_ms"] = round(st.median(x[k] for x in reps) * 1000, 3)
            rows.append(row)
        with open(out / f"{arch}_pergambar.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        pickle.dump(preds, open(out / f"{arch}_preds.pkl", "wb"))

        tot = [r["total_ms"] for r in rows]
        s = {"latensi_ms_rata": round(st.mean(tot), 3), "latensi_ms_median": round(st.median(tot), 3),
             "latensi_ms_p95": round(pct(tot, 95), 3), "latensi_ms_maks": round(max(tot), 3),
             "FPS_dari_rata": round(1000 / st.mean(tot), 2), "det_per_gambar_rata": round(st.mean(r["n_det"] for r in rows), 1),
             "tahap_ms_rata": {k[:-3]: round(st.mean(r[k] for r in rows), 3)
                              for k in rows[0] if k.endswith("_ms") and k != "total_ms"}}
        print(f"   latensi rata {s['latensi_ms_rata']} ms | median {s['latensi_ms_median']} | p95 {s['latensi_ms_p95']} "
              f"| FPS {s['FPS_dari_rata']} | det/gambar {s['det_per_gambar_rata']}")
        print(f"   per tahap (ms): {s['tahap_ms_rata']}")

        if a.sustain > 0:
            print(f"   idle {a.idle:.0f} s, lalu kontinu {a.sustain:.0f} s ...")
            sens = Sensors()
            print(f"   {sens.describe()}")
            with Tegra(out / f"{arch}_idle.tegra"), sens:
                time.sleep(a.idle)
            idle_s = sens.summary()
            n, per_min, t_start = 0, [], time.perf_counter()
            sens = Sensors()
            with Tegra(out / f"{arch}_sustain.tegra"), sens:
                t_min, n_min = t_start, 0
                while time.perf_counter() - t_start < a.sustain:
                    run(data[n % len(data)][1], {})
                    n += 1
                    n_min += 1
                    now = time.perf_counter()
                    if now - t_min >= 60:
                        per_min.append(round(n_min / (now - t_min), 2))
                        t_min, n_min = now, 0
                t_end = time.perf_counter()  # sebelum tegrastats dihentikan, supaya waktu berhentinya tidak ikut
            dur = t_end - t_start
            fps = n / dur
            sus_s = sens.summary()
            if not SUDO_TEGRA and not sens.rails:
                print("   [info] daya tidak terbaca tanpa root; jalankan 'sudo -v' lalu tambahkan --sudo-tegra")
            idle = {**parse_tegra(out / f"{arch}_idle.tegra"), **idle_s}
            sus = {**parse_tegra(out / f"{arch}_sustain.tegra"), **sus_s}
            s["kontinu"] = {"durasi_s": round(dur, 1), "frame": n, "FPS": round(fps, 2), "FPS_per_menit": per_min,
                            "idle": idle, "kontinu": sus}
            if sus.get("daya_total_mW_rata"):
                p = sus["daya_total_mW_rata"]
                s["kontinu"]["energi_per_frame_mJ"] = round(p / fps, 2)
                if idle.get("daya_total_mW_rata"):
                    s["kontinu"]["energi_dinamis_per_frame_mJ"] = round((p - idle["daya_total_mW_rata"]) / fps, 2)
            print(f"   kontinu: FPS {s['kontinu']['FPS']} | daya {sus.get('daya_total_mW_rata')} mW | "
                  f"energi/frame {s['kontinu'].get('energi_per_frame_mJ')} mJ | GPU load {sus.get('GPU_load_pct_rata')}% | "
                  f"suhu GPU maks {sus.get('suhu_GPU_C_maks')} C")
        s["RSS_proses_puncak_MB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        mem_avail_mb()
        if MEM["awal"] is not None and MEM["min"] is not None:
            s["memori"] = {"MemAvailable_awal_MB": round(MEM["awal"], 1), "MemAvailable_min_MB": round(MEM["min"], 1),
                           "RAM_terpakai_puncak_MB": round(MEM["awal"] - MEM["min"], 1)}
            print(f"   RAM terpakai puncak (penurunan MemAvailable): {s['memori']['RAM_terpakai_puncak_MB']} MB "
                  f"| RSS puncak {s['RSS_proses_puncak_MB']} MB")
        summary["arsitektur"][arch] = s

    old = out / "ringkasan.json"
    if old.exists():
        prev = json.load(open(old))
        prev["arsitektur"].update(summary["arsitektur"])
        summary["arsitektur"] = prev["arsitektur"]
    json.dump(summary, open(old, "w"), indent=2)
    print(f"\nSelesai. Hasil di {out}/ (ringkasan.json, *_pergambar.csv, *_preds.pkl, *.tegra)")


if __name__ == "__main__":
    main()
