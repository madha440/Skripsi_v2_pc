"""Ekspor prediksi per sel single-stage untuk membangun confusion matrix.

Letakkan di  src/eval/export_single_stage_preds.py  dan jalankan dari ROOT proyek:

    python src/eval/export_single_stage_preds.py --config configs/compare_s0.yaml

Keluaran di results/compare/:
    <name>_single_preds.csv    prediksi per sel: fold, image, true, pred, conf

Setelah skrip ini selesai, jalankan:
    python src/eval/plot_confusion_matrix.py --model single_stage --name compare_s0
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]

CLASS_NAMES = [
    "Burr", "Eliptocyte", "Hypochromia", "Macrocyte", "Microcyte",
    "Normal", "Ovalocyte", "Schistocyte", "Spherocyte", "Stomatocyte",
    "Target", "Teardrop", "Uncategorized",
]


def load_gt(img_path, hw):
    import cv2
    H, W = hw
    lbl = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
    cls, masks = [], []
    for ln in open(lbl):
        t = ln.split()
        if len(t) < 7:
            continue
        pts = np.array(t[1:], dtype=float).reshape(-1, 2) * np.array([W, H])
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        cls.append(int(t[0]))
        masks.append(m)
    return np.array(cls, dtype=int), (np.stack(masks) if masks else np.zeros((0, H, W), np.uint8))


def mask_iou_np(pred_masks, gt_masks):
    """IoU antara setiap pasang mask prediksi dan GT. Pred: (P,H,W), GT: (G,H,W)."""
    if len(pred_masks) == 0 or len(gt_masks) == 0:
        return np.zeros((len(pred_masks), len(gt_masks)), np.float32)
    p = pred_masks.reshape(len(pred_masks), -1).astype(np.float32)
    g = gt_masks.reshape(len(gt_masks), -1).astype(np.float32)
    inter = p @ g.T
    union = p.sum(1)[:, None] + g.sum(1)[None, :] - inter
    return (inter / np.maximum(union, 1)).astype(np.float32)


def greedy_match(iou, thr=0.5):
    P, G = iou.shape
    match = -np.ones(P, dtype=int)
    if G == 0:
        return match
    taken = np.zeros(G, bool)
    for j in range(P):
        v = np.where(taken, -1.0, iou[j])
        g = int(v.argmax())
        if v[g] >= thr:
            match[j], taken[g] = g, True
    return match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--iou_match", type=float, default=0.5)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO
    from ultralytics.engine.results import Results

    def to_np(x):
        return x.cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

    cfg = yaml.safe_load(open(ROOT / args.config))
    name = cfg["name"]
    folds = args.folds if args.folds else list(range(cfg["n_folds"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_path = ROOT / "results" / "compare" / f"{name}_single_preds.csv"
    rows = []

    for k in folds:
        fold_dir = ROOT / cfg["folds_dir"] / f"fold_{k}"
        best = ROOT / cfg["single_run"] / f"fold_{k}" / "weights" / "best.pt"
        if not best.exists():
            print(f"[fold {k}] Tidak ada {best}, dilewati")
            continue
        model = YOLO(str(best))
        test_paths = [Path(l.strip()) for l in open(fold_dir / "test.txt") if l.strip()]
        print(f"[fold {k}] prediksi {len(test_paths)} gambar...")

        for r in model.predict(
            source=[str(p) for p in test_paths],
            imgsz=cfg["imgsz"], conf=cfg["conf_min"], iou=cfg["nms_iou"],
            max_det=cfg["max_det"], retina_masks=True,
            agnostic_nms=cfg.get("single_agnostic_nms", True),
            verbose=False, stream=True,
        ):
            assert isinstance(r, Results)
            path = Path(r.path)
            gt_cls, gt_masks = load_gt(path, r.orig_shape)
            if r.masks is None or r.boxes is None or len(r.boxes) == 0:
                continue
            pred_masks = to_np(r.masks.data).astype(np.uint8)
            pred_cls = to_np(r.boxes.cls).astype(int)
            pred_conf = to_np(r.boxes.conf)
            iou = mask_iou_np(pred_masks, gt_masks)
            order = np.argsort(-pred_conf)
            iou_sorted = iou[order]
            match = greedy_match(iou_sorted, args.iou_match)
            for j, g in enumerate(match):
                if g >= 0:
                    rows.append([k, path.name, int(gt_cls[g]),
                                 int(pred_cls[order[j]]), round(float(pred_conf[order[j]]), 4)])

    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "image", "true", "pred", "conf"])
        w.writerows(rows)

    # Ringkasan
    cm = np.zeros((13, 13), dtype=int)
    for _, _, t, p, _ in rows:
        cm[t, p] += 1
    acc = np.diag(cm).sum() / cm.sum() if cm.sum() > 0 else 0
    sup = cm.sum(1)
    rec = np.divide(np.diag(cm).astype(float), sup, where=sup > 0, out=np.zeros(13))
    bal_acc = rec[sup > 0].mean()
    print(f"\nSelesai: {len(rows)} sel cocok | acc {acc:.3f} | bal_acc {bal_acc:.3f}")
    print(f"Disimpan: {out_path}")
    print("\nSekarang jalankan:")
    print(f"  python src/eval/plot_confusion_matrix.py --model single_stage --name {name}")


if __name__ == "__main__":
    main()
