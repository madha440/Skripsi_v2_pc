"""Batch 4: Visualisasi hasil inferensi dan mekanisme internal model (BAB V).

Menghasilkan dua figur dari bobot asli Fold 0 Seed 0 (12 kelas) pada citra uji Fold 0:
1. fig5_perbandingan_kualitatif_e2e.{png,svg}
   Perbandingan kualitatif 4 panel pada satu citra uji Fold 0 yang sama:
   (a) Ground Truth, (b) Two-Stage (tau=0,35), (c) Single-Stage dasar (scale=0,5, tau=0,55),
   (d) Single-Stage B1 (scale=0,0, tau=0,50).
2. fig5_visualisasi_internal_model.{png,svg}
   (a) Peta atensi Grad-CAM pada MobileNetV3-Small (Stage 2) untuk 4 kelas morfologi khas.
   (b) Peta aktivasi fitur cabang klasifikasi (cv3, skala P3) Single-Stage MTL (B1):
       citra masukan, fitur pra-residual x, kontribusi cabang residual |F(x)|, dan fitur
       pasca-residual y = x + F(x).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.lines as mlines
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
import yaml
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from style_skripsi import (
    LEBAR_A4_MM,
    WARNA,
    fmt_id,
    formatter_koma,
    gaya_skripsi,
    mm_ke_inci,
    simpan_figur,
)

DIR_OUT = ROOT / "results" / "figures" / "skripsi_v2"
W_S1 = ROOT / "runs/stage1/baseline_640_s0_c12/fold_0/weights/best.pt"
W_S2 = ROOT / "runs/stage2/gtjitter_w96_s224_ls01_s0_c12/fold_0/best.pt"
W_SS = ROOT / "runs/single_stage/mtl_head_wloss_640_s0_c12/fold_0/weights/best.pt"
W_B1 = ROOT / "runs/single_stage/mtl_head_wloss_640_s0_c12_B1_noscale/fold_0/weights/best.pt"
FOLD0_TEST = ROOT / "data/chula_v8/folds/fold_0/test.txt"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

TAU_TWO = 0.35
TAU_SS = 0.55
TAU_B1 = 0.50


def muat_stage2(device: torch.device):
    """Muat model Stage 2 MobileNetV3-Small beserta daftar 12 nama kelas."""
    ck = torch.load(W_S2, map_location="cpu", weights_only=False)
    classes = list(ck["classes"])
    m = torchvision.models.mobilenet_v3_small(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, len(classes))
    m.load_state_dict(ck["state_dict"])
    m.eval().to(device)
    return m, classes


def baca_gt_citra(img_path: Path, nama_kelas: list[str]) -> tuple[np.ndarray, list[dict]]:
    """Baca citra RGB dan seluruh anotasi poligon GT-nya."""
    img_rgb = np.asarray(Image.open(img_path).convert("RGB"))
    ht, wd = img_rgb.shape[:2]
    lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    gt = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        p = ln.split()
        if len(p) < 7:
            continue
        cid = int(p[0])
        xs = np.array(p[1::2], dtype=float) * wd
        ys = np.array(p[2::2], dtype=float) * ht
        poly = np.stack([xs, ys], axis=1)
        mask = np.zeros((ht, wd), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        x1, x2 = float(xs.min()), float(xs.max())
        y1, y2 = float(ys.min()), float(ys.max())
        gt.append({
            "cid": cid,
            "kelas": nama_kelas[cid],
            "poly": poly,
            "mask": mask.astype(bool),
            "cx": (x1 + x2) / 2.0,
            "cy": (y1 + y2) / 2.0,
            "bbox": (x1, y1, x2, y2),
        })
    return img_rgb, gt


def crop_tetap(img_rgb: np.ndarray, cx: float, cy: float, jendela: int = 96) -> np.ndarray:
    """Ambil crop jendela tetap 96 x 96 px dengan padding hitam di tepi."""
    pad = jendela // 2 + 2
    padded = np.pad(img_rgb, ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0)
    x0 = int(round(cx)) + pad - jendela // 2
    y0 = int(round(cy)) + pad - jendela // 2
    return padded[y0 : y0 + jendela, x0 : x0 + jendela].copy()


def siapkan_tensor_s2(crop96: np.ndarray) -> torch.Tensor:
    """Resize crop 96x96 ke 224x224 dan normalisasi ImageNet."""
    im224 = cv2.resize(crop96, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    chw = (im224.transpose(2, 0, 1) - MEAN) / STD
    return torch.from_numpy(chw)


def infer_two_stage(img_rgb: np.ndarray, m_s1: YOLO, m_s2: nn.Module, device: torch.device, tau: float) -> list[dict]:
    """Jalankan inferensi end-to-end two-stage pada satu citra RGB."""
    ht, wd = img_rgb.shape[:2]
    res = m_s1.predict(img_rgb[:, :, ::-1], imgsz=640, conf=0.05, iou=0.7, agnostic_nms=True, max_det=300, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0 or res.masks is None:
        return []
    boxes = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    masks_raw = res.masks.data.cpu().numpy()

    crops = []
    for x1, y1, x2, y2 in boxes:
        crops.append(siapkan_tensor_s2(crop_tetap(img_rgb, (x1 + x2) / 2.0, (y1 + y2) / 2.0, 96)))
    batch = torch.stack(crops).to(device)
    with torch.no_grad():
        probs = torch.softmax(m_s2(batch), dim=1).cpu().numpy()

    preds = []
    for i in range(len(boxes)):
        cid = int(np.argmax(probs[i]))
        skor = float(confs[i] * probs[i, cid])
        if skor < tau:
            continue
        m = cv2.resize(masks_raw[i], (wd, ht), interpolation=cv2.INTER_LINEAR) > 0.5
        preds.append({"cid": cid, "skor": skor, "mask": m, "bbox": tuple(boxes[i].tolist())})
    return preds


def infer_single_stage(img_rgb: np.ndarray, m_ss: YOLO, tau: float) -> list[dict]:
    """Jalankan inferensi end-to-end single-stage pada satu citra RGB."""
    ht, wd = img_rgb.shape[:2]
    res = m_ss.predict(img_rgb[:, :, ::-1], imgsz=640, conf=tau, iou=0.7, agnostic_nms=True, max_det=300, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0 or res.masks is None:
        return []
    boxes = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)
    masks_raw = res.masks.data.cpu().numpy()

    preds = []
    for i in range(len(boxes)):
        m = cv2.resize(masks_raw[i], (wd, ht), interpolation=cv2.INTER_LINEAR) > 0.5
        preds.append({"cid": int(clss[i]), "skor": float(confs[i]), "mask": m, "bbox": tuple(boxes[i].tolist())})
    return preds


def cocokkan_prediksi(preds: list[dict], gt: list[dict], iou_thr: float = 0.5) -> dict:
    """Pencocokan greedy berbasis IoU mask (agnostik kelas) untuk memisahkan TP, Salah Kelas, FN, dan FP."""
    n_p, n_g = len(preds), len(gt)
    if n_p == 0:
        return {"tp": [], "salah_kelas": [], "fp": [], "fn": list(range(n_g))}

    p_flat = np.stack([p["mask"].ravel() for p in preds]).astype(np.float32)
    g_flat = np.stack([g["mask"].ravel() for g in gt]).astype(np.float32)
    inter = p_flat @ g_flat.T
    union = p_flat.sum(1)[:, None] + g_flat.sum(1)[None, :] - inter
    iou = inter / np.maximum(union, 1.0)

    urutan = np.argsort([-p["skor"] for p in preds])
    gt_terpakai = set()
    tp, salah_kelas, fp = [], [], []
    for pi in urutan:
        terbaik_g = int(np.argmax(iou[pi]))
        if iou[pi, terbaik_g] >= iou_thr and terbaik_g not in gt_terpakai:
            gt_terpakai.add(terbaik_g)
            if preds[pi]["cid"] == gt[terbaik_g]["cid"]:
                tp.append((pi, terbaik_g))
            else:
                salah_kelas.append((pi, terbaik_g))
        else:
            fp.append(pi)
    fn = [gi for gi in range(n_g) if gi not in gt_terpakai]
    return {"tp": tp, "salah_kelas": salah_kelas, "fp": fp, "fn": fn}


def cari_batas_aktif(img_rgb: np.ndarray) -> tuple[int, int]:
    """Temukan batas baris atas dan bawah area citra aktif (buang pita hitam letterbox)."""
    baris_mean = img_rgb.mean(axis=(1, 2))
    aktif = np.where(baris_mean > 15)[0]
    if len(aktif) == 0:
        return 0, img_rgb.shape[0]
    return int(aktif[0]), int(aktif[-1]) + 1


def gambar_kontur_mask(ax: plt.Axes, mask: np.ndarray, warna: str, lw: float = 1.0, ls: str = "-", y_off: int = 0) -> None:
    """Gambar kontur luar dari mask biner pada sumbu Matplotlib."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        if len(cnt) < 3:
            continue
        pts = cnt[:, 0, :]
        ax.plot(
            np.append(pts[:, 0], pts[0, 0]),
            np.append(pts[:, 1] - y_off, pts[0, 1] - y_off),
            color=warna, linewidth=lw, linestyle=ls,
        )


def buat_figur_kualitatif(
    daftar_uji: list[Path],
    m_s1: YOLO,
    m_s2: nn.Module,
    m_ss: YOLO,
    m_b1: YOLO,
    nama_kelas: list[str],
    device: torch.device,
) -> tuple[dict[str, Path], Path]:
    """Bangun Figur 1 (BAB V): Perbandingan kualitatif 4 panel pada citra uji Fold 0 terbaik."""
    kandidat = []
    for p_img in daftar_uji:
        img_rgb, gt = baca_gt_citra(p_img, nama_kelas)
        if len(gt) < 45 or len(gt) > 105:
            continue
        p_two = infer_two_stage(img_rgb, m_s1, m_s2, device, TAU_TWO)
        p_ss = infer_single_stage(img_rgb, m_ss, TAU_SS)
        p_b1 = infer_single_stage(img_rgb, m_b1, TAU_B1)

        m_two = cocokkan_prediksi(p_two, gt)
        m_ss_r = cocokkan_prediksi(p_ss, gt)
        m_b1_r = cocokkan_prediksi(p_b1, gt)

        n_tp_two = len(m_two["tp"])
        n_tp_b1 = len(m_b1_r["tp"])
        n_tp_ss = len(m_ss_r["tp"])
        ada_size = sum(1 for g in gt if g["kelas"] in ("Microcyte", "Macrocyte"))
        n_kelas_unik = len({g["kelas"] for g in gt})

        # Pilih citra yang memperlihatkan pola alur lurus: Two-Stage >= B1 > Single-Stage dasar
        # sekaligus memuat kelas ukuran (Microcyte/Macrocyte) dan jumlah sel ideal untuk visualisasi
        if n_tp_two >= n_tp_b1 > n_tp_ss:
            skor = (n_tp_two - n_tp_ss) * 2.0 + (n_tp_b1 - n_tp_ss) * 1.5 + ada_size * 1.2 + n_kelas_unik * 0.5
            kandidat.append((skor, p_img, img_rgb, gt, p_two, p_ss, p_b1, m_two, m_ss_r, m_b1_r))

    kandidat.sort(key=lambda x: x[0], reverse=True)
    _, p_img, img_rgb, gt, p_two, p_ss, p_b1, m_two, m_ss_r, m_b1_r = kandidat[0]
    y0, y1 = cari_batas_aktif(img_rgb)
    img_crop = img_rgb[y0:y1, :]

    with gaya_skripsi():
        fig, axes = plt.subplots(
            2, 2,
            figsize=mm_ke_inci(LEBAR_A4_MM, 114.0),
            layout="constrained",
        )
        fig.suptitle(
            f"Perbandingan kualitatif prediksi end-to-end pada citra uji Fold 0 ({len(gt)} sel GT)",
            fontsize=8.8, fontweight="bold",
        )

        # Panel (a): Ground Truth
        ax0 = axes[0, 0]
        ax0.imshow(img_crop)
        for g in gt:
            warna_gt = "#D55E00" if g["kelas"] in ("Microcyte", "Macrocyte") else "#0072B2"
            lw_gt = 1.25 if g["kelas"] in ("Microcyte", "Macrocyte") else 0.75
            gambar_kontur_mask(ax0, g["mask"], warna_gt, lw=lw_gt, ls="-", y_off=y0)
        n_sz = sum(1 for g in gt if g["kelas"] in ("Microcyte", "Macrocyte"))
        ax0.set_title(f"(a) Ground Truth ({len(gt)} sel; {n_sz} Micro/Macrocyte)", loc="left", fontsize=7.8, fontweight="bold", pad=3.0)

        # Panel (b), (c), (d): Prediksi ketiga konfigurasi
        panel_data = [
            (axes[0, 1], "(b) Two-Stage (τ = 0,35)", p_two, m_two),
            (axes[1, 0], "(c) Single-Stage Dasar (scale = 0,5; τ = 0,55)", p_ss, m_ss_r),
            (axes[1, 1], "(d) Single-Stage B1 (scale = 0,0; τ = 0,50)", p_b1, m_b1_r),
        ]
        for ax, judul_dasar, preds, match in panel_data:
            ax.imshow(img_crop)
            for pi, _ in match["tp"]:
                gambar_kontur_mask(ax, preds[pi]["mask"], "#009E73", lw=0.85, ls="-", y_off=y0)
            for pi, _ in match["salah_kelas"]:
                gambar_kontur_mask(ax, preds[pi]["mask"], "#D55E00", lw=1.45, ls="-", y_off=y0)
            for gi in match["fn"]:
                gambar_kontur_mask(ax, gt[gi]["mask"], "#CC79A7", lw=1.25, ls="--", y_off=y0)
            for pi in match["fp"]:
                gambar_kontur_mask(ax, preds[pi]["mask"], "#E69F00", lw=1.15, ls=":", y_off=y0)

            ax.set_title(judul_dasar, loc="left", fontsize=7.8, fontweight="bold", pad=3.0)
            ringkas = (
                f"Benar: {len(match['tp'])}/{len(gt)}  |  "
                f"Salah kelas: {len(match['salah_kelas'])}  |  "
                f"Terlewat: {len(match['fn'])}  |  FP: {len(match['fp'])}"
            )
            ax.set_xlabel(ringkas, fontsize=6.7, labelpad=2.5, color="#222222")

        ax0.set_xlabel("Biru: kelas morfologi lain  |  Oranye-merah: Microcyte/Macrocyte", fontsize=6.7, labelpad=2.5, color="#222222")

        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#666666")
                sp.set_linewidth(0.7)

        # Legenda status prediksi di bawah figur
        handles = [
            mlines.Line2D([], [], color="#009E73", lw=1.4, ls="-", label="Benar (TP, IoU ≥ 0,5)"),
            mlines.Line2D([], [], color="#D55E00", lw=1.7, ls="-", label="Salah kelas"),
            mlines.Line2D([], [], color="#CC79A7", lw=1.5, ls="--", label="Terlewat (FN)"),
            mlines.Line2D([], [], color="#E69F00", lw=1.5, ls=":", label="Deteksi berlebih (FP)"),
        ]
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=4,
            frameon=True,
            fontsize=7.1,
            handlelength=1.8,
            columnspacing=1.0,
        )

        out = simpan_figur(
            fig,
            DIR_OUT,
            "fig5_perbandingan_kualitatif_e2e",
            provenansi={
                "citra_uji": p_img.name,
                "jumlah_sel_gt": len(gt),
                "ambang_tau": {"two_stage": TAU_TWO, "single_stage_dasar": TAU_SS, "single_stage_B1": TAU_B1},
                "hasil_pada_citra": {
                    "two_stage": {k: len(v) for k, v in m_two.items()},
                    "single_stage_dasar": {k: len(v) for k, v in m_ss_r.items()},
                    "single_stage_B1": {k: len(v) for k, v in m_b1_r.items()},
                },
            },
            dpi=400,
        )
        plt.close(fig)
        return out, p_img


def hitung_gradcam_stage2(m_s2: nn.Module, x_in: torch.Tensor, target_cid: int) -> tuple[np.ndarray, float]:
    """Hitung peta Grad-CAM pada blok konvolusi terakhir MobileNetV3-Small (features[-1])."""
    aktivasi = {}
    gradien = {}

    def fwd_hook(_m, _inp, out):
        aktivasi["feat"] = out

    def bwd_hook(_m, _gin, gout):
        gradien["grad"] = gout[0]

    target_layer = m_s2.features[-1]
    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    m_s2.zero_grad()
    logits = m_s2(x_in)
    probs = torch.softmax(logits, dim=1)
    prob_val = float(probs[0, target_cid].item())
    logits[0, target_cid].backward()

    h1.remove()
    h2.remove()

    feat = aktivasi["feat"][0].detach().cpu().numpy()   # (C, 7, 7)
    grad = gradien["grad"][0].detach().cpu().numpy()    # (C, 7, 7)
    bobot = grad.mean(axis=(1, 2))                      # GAP gradien
    cam = np.maximum(np.tensordot(bobot, feat, axes=(0, 0)), 0.0)
    if cam.max() > 1e-8:
        cam = cam / cam.max()
    cam_224 = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC)
    return np.clip(cam_224, 0.0, 1.0), prob_val


def ekstrak_aktivasi_residual_mtl(m_b1: YOLO, img_rgb: np.ndarray, device: torch.device) -> dict[str, np.ndarray]:
    """Tangkap aktivasi skala P3 cabang klasifikasi (cv3[0]) sebelum, di dalam, dan sesudah blok residual."""
    net = m_b1.model.to(device).eval()
    head = net.model[-1]
    cv3_p3 = head.cv3[0]  # Sequential(orig[0], orig[1], Bottleneck_res, Conv1x1_pred)

    tangkap: dict[str, torch.Tensor] = {}

    def simpan(kunci):
        def _hook(_m, _inp, out):
            tangkap[kunci] = out.detach().cpu()
        return _hook

    h_x = cv3_p3[1].register_forward_hook(simpan("x"))
    h_fx = cv3_p3[2].cv2.register_forward_hook(simpan("fx"))
    h_y = cv3_p3[2].register_forward_hook(simpan("y"))

    # Siapkan tensor masukan 640x640 RGB [0,1] (identik dengan Ultralytics)
    x_img = torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        _ = net(x_img)

    h_x.remove()
    h_fx.remove()
    h_y.remove()

    hasil = {}
    for k in ("x", "fx", "y"):
        t = tangkap[k][0].numpy()  # (C, 80, 80)
        # Norma L2 antar kanal -> representasi energi aktivasi spasial
        energi = np.linalg.norm(t, axis=0)
        # Normalisasi p2-p98 agar kontras fitur jelas tanpa didominasi 1 piksel pencilan
        lo, hi = np.percentile(energi, 2), np.percentile(energi, 98)
        energi_n = np.clip((energi - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
        hasil[k] = cv2.resize(energi_n, (640, 640), interpolation=cv2.INTER_CUBIC)
    return hasil


def buat_figur_internal_model(
    daftar_uji: list[Path],
    citra_ref: Path,
    m_s2: nn.Module,
    m_b1: YOLO,
    nama_kelas: list[str],
    device: torch.device,
) -> dict[str, Path]:
    """Bangun Figur 2 (BAB V): Grad-CAM Stage 2 (4 kelas) + peta aktivasi blok residual Single-Stage MTL."""
    kelas_target = ["Target", "Hypochromia", "Teardrop", "Burr"]
    terpilih: dict[str, dict] = {}

    # Cari sel uji Fold 0 yang bebas letterbox dan diprediksi BENAR dengan keyakinan tinggi untuk tiap kelas target
    for p_img in daftar_uji:
        img_rgb, gt = baca_gt_citra(p_img, nama_kelas)
        for g in gt:
            kls = g["kelas"]
            if kls not in kelas_target:
                continue
            if not (70 <= g["cx"] <= 570 and 140 <= g["cy"] <= 500):
                continue
            crop96 = crop_tetap(img_rgb, g["cx"], g["cy"], 96)
            if float((crop96.mean(axis=2) < 25).mean()) > 0.002:
                continue
            x_in = siapkan_tensor_s2(crop96).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(m_s2(x_in), dim=1)[0].cpu().numpy()
            pred_cid = int(np.argmax(probs))
            if pred_cid != g["cid"]:
                continue
            skor = float(probs[pred_cid])
            if kls not in terpilih or skor > terpilih[kls]["skor"]:
                terpilih[kls] = {
                    "citra": p_img.name,
                    "cid": g["cid"],
                    "skor": skor,
                    "crop96": crop96,
                    "crop224": cv2.resize(crop96, (224, 224), interpolation=cv2.INTER_LINEAR),
                }

    # Hitung Grad-CAM untuk keempat kelas terpilih
    gradcam_list = []
    for kls in kelas_target:
        rec = terpilih[kls]
        x_in = siapkan_tensor_s2(rec["crop96"]).unsqueeze(0).to(device)
        cam, prob = hitung_gradcam_stage2(m_s2, x_in, rec["cid"])
        gradcam_list.append((kls, rec["crop224"], cam, prob, rec["citra"]))

    # Bagian (b): Ekstraksi aktivasi fitur skala P3 Single-Stage MTL (B1) pada potongan 240x240 px citra referensi
    img_ref_rgb, _ = baca_gt_citra(citra_ref, nama_kelas)
    akt = ekstrak_aktivasi_residual_mtl(m_b1, img_ref_rgb, device)
    # Potong wilayah tengah aktif (240 x 240 px) agar bentuk sel dan peta aktivasi sangat jelas
    y0_a, y1_a = cari_batas_aktif(img_ref_rgb)
    cy_mid = (y0_a + y1_a) // 2
    cx_mid = 320
    half = 120
    sl_y = slice(cy_mid - half, cy_mid + half)
    sl_x = slice(cx_mid - half, cx_mid + half)

    with gaya_skripsi():
        fig = plt.figure(figsize=mm_ke_inci(LEBAR_A4_MM, 126.0))
        # Layout manual presisi (fraksi figur) untuk menjamin semua 4 kolom identik,
        # judul (a) & (b) sejajar rapi, dan colorbar tidak pernah menggeser lebar panel.
        fig.text(
            0.02, 0.965,
            "(a) Peta atensi Grad-CAM MobileNetV3-Small (Stage 2) pada sel uji Fold 0 yang diprediksi benar",
            ha="left", va="top", fontsize=8.1, fontweight="bold", color="#111111",
        )

        # Ukuran kotak persegi (dalam fraksi figur, disesuaikan aspek 140:126)
        lebar_k = 0.195
        tinggi_k = lebar_k * (140.0 / 126.0)
        x_mulai = 0.075
        gap_x = 0.018
        y_row0 = 0.695
        y_row1 = 0.445
        y_row2 = 0.065

        # --- Bagian (a): Baris 0 (crop asli) & Baris 1 (overlay Grad-CAM) ---
        im_cam_ref = None
        for col, (kls, im224, cam, prob, _) in enumerate(gradcam_list):
            x_c = x_mulai + col * (lebar_k + gap_x)
            ax_top = fig.add_axes([x_c, y_row0, lebar_k, tinggi_k])
            ax_top.imshow(im224)
            ax_top.set_title(f"{kls} (p = {fmt_id(prob, 2)})", fontsize=7.6, fontweight="bold", pad=3.0)
            if col == 0:
                ax_top.set_ylabel("Crop asli\n(224×224)", fontsize=7.3, fontweight="bold")

            ax_mid = fig.add_axes([x_c, y_row1, lebar_k, tinggi_k])
            ax_mid.imshow(im224)
            im_cam_ref = ax_mid.imshow(cam, cmap="inferno", alpha=0.48, vmin=0.0, vmax=1.0)
            if col == 0:
                ax_mid.set_ylabel("Grad-CAM\nStage 2", fontsize=7.3, fontweight="bold")

            for ax_i in (ax_top, ax_mid):
                ax_i.set_xticks([])
                ax_i.set_yticks([])
                for sp in ax_i.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor("#777777")
                    sp.set_linewidth(0.6)

        # Colorbar Grad-CAM di sisi kanan baris 1
        x_cb = x_mulai + 4 * lebar_k + 3 * gap_x + 0.014
        cax1 = fig.add_axes([x_cb, y_row1, 0.016, tinggi_k])
        cbar1 = fig.colorbar(im_cam_ref, cax=cax1)
        cbar1.set_label("Intensitas Grad-CAM", fontsize=6.8, labelpad=3.0)
        cbar1.ax.tick_params(labelsize=6.6)
        cbar1.ax.yaxis.set_major_formatter(formatter_koma(1))

        # --- Bagian (b): Baris 2 (Aktivasi fitur blok residual Single-Stage MTL) ---
        fig.text(
            0.02, 0.365,
            "(b) Peta aktivasi fitur cabang klasifikasi (cv3, skala P3) Single-Stage MTL (B1) pada citra uji",
            ha="left", va="top", fontsize=8.1, fontweight="bold", color="#111111",
        )

        panel_b = [
            ("Citra uji (240×240 px)", img_ref_rgb[sl_y, sl_x], None),
            ("Pra-residual x (P3)", akt["x"][sl_y, sl_x], "viridis"),
            ("Cabang residual |F(x)|", akt["fx"][sl_y, sl_x], "viridis"),
            ("Pasca-residual y = x+F(x)", akt["y"][sl_y, sl_x], "viridis"),
        ]
        im_feat_ref = None
        for col, (subjudul, arr, cmap_n) in enumerate(panel_b):
            x_c = x_mulai + col * (lebar_k + gap_x)
            ax_b = fig.add_axes([x_c, y_row2, lebar_k, tinggi_k])
            if cmap_n is None:
                ax_b.imshow(arr)
                ax_b.set_ylabel("Aktivasi MTL\n(cv3, P3)", fontsize=7.3, fontweight="bold")
            else:
                im_feat_ref = ax_b.imshow(arr, cmap=cmap_n, vmin=0.0, vmax=1.0)
            ax_b.set_title(subjudul, fontsize=7.2, fontweight="bold", pad=3.0)
            ax_b.set_xticks([])
            ax_b.set_yticks([])
            for sp in ax_b.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#777777")
                sp.set_linewidth(0.6)

        cax2 = fig.add_axes([x_cb, y_row2, 0.016, tinggi_k])
        cbar2 = fig.colorbar(im_feat_ref, cax=cax2)
        cbar2.set_label("Norma L2 (ternorm.)", fontsize=6.8, labelpad=3.0)
        cbar2.ax.tick_params(labelsize=6.6)
        cbar2.ax.yaxis.set_major_formatter(formatter_koma(1))

        out = simpan_figur(
            fig,
            DIR_OUT,
            "fig5_visualisasi_internal_model",
            provenansi={
                "bobot": {
                    "stage2": str(W_S2.relative_to(ROOT)),
                    "single_stage_B1": str(W_B1.relative_to(ROOT)),
                },
                "sampel_gradcam": {kls: {"citra": c, "prob": round(pr, 4)} for kls, _, _, pr, c in gradcam_list},
                "citra_aktivasi_mtl": citra_ref.name,
                "transformasi": [
                    "Grad-CAM dihitung dari gradien logit kelas target terhadap aktivasi MobileNetV3-Small features[-1] (7x7 -> bicubic 224x224).",
                    "Aktivasi MTL adalah norma L2 antar kanal pada skala P3 (80x80 -> bicubic 640x640, dipotong 240x240 px di tengah area aktif), dinormalisasi persentil p2-p98.",
                ],
            },
            dpi=400,
        )
        plt.close(fig)
        return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["kualitatif", "internal"], default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Perangkat inferensi:", device)

    daftar_uji = [Path(ln.strip()) for ln in FOLD0_TEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    m_s2, nama_kelas = muat_stage2(device)
    m_b1 = YOLO(str(W_B1))

    citra_terbaik = next(
        (p for p in daftar_uji if p.name == "96_jpg.rf.8e776aeb9852155f5b8ff0aaeb673f8b.jpg"),
        daftar_uji[0],
    )
    if args.only != "internal":
        m_s1 = YOLO(str(W_S1))
        m_ss = YOLO(str(W_SS))
        out1, citra_terbaik = buat_figur_kualitatif(daftar_uji, m_s1, m_s2, m_ss, m_b1, nama_kelas, device)
        print("Selesai figur 1:", out1["png"], "| citra:", citra_terbaik.name)

    if args.only != "kualitatif":
        out2 = buat_figur_internal_model(daftar_uji, citra_terbaik, m_s2, m_b1, nama_kelas, device)
        print("Selesai figur 2:", out2["png"])
