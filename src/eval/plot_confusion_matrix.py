"""Plot confusion matrix untuk Stage 2 dan single-stage MTL.

Letakkan di  src/eval/plot_confusion_matrix.py  dan jalankan dari ROOT proyek:

    # Stage 2 (dari file OOF yang sudah ada):
    python src/eval/plot_confusion_matrix.py --model stage2 --name gtjitter_w96_s224_ls01_s0

    # Single-stage (dari file compare_architectures):
    python src/eval/plot_confusion_matrix.py --model single_stage --name compare_s0

    # Keduanya sekaligus:
    python src/eval/plot_confusion_matrix.py --model stage2 --name gtjitter_w96_s224_ls01_s0
    python src/eval/plot_confusion_matrix.py --model single_stage --name compare_s0

Keluaran di results/figures/:
    cm_stage2_<name>.png       confusion matrix Stage 2 (normalized dan raw)
    cm_single_stage_<name>.png confusion matrix single-stage (normalized dan raw)
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "Burr", "Eliptocyte", "Hypochromia", "Macrocyte", "Microcyte",
    "Normal", "Ovalocyte", "Schistocyte", "Spherocyte", "Stomatocyte",
    "Target", "Teardrop", "Uncategorized",
]
SHORT = [
    "Burr", "Elip", "Hypo", "Macro", "Micro",
    "Norm", "Oval", "Schi", "Sphe", "Stom",
    "Targ", "Tear", "Unc",
]
NC = len(CLASS_NAMES)


def build_cm_stage2(name):
    """Baca file OOF Stage 2 dan bangun confusion matrix."""
    oof = ROOT / "results" / "stage2" / f"{name}_oof.csv"
    if not oof.exists():
        raise FileNotFoundError(f"Tidak ada {oof}. Pastikan nama eksperimen benar.")
    cm = np.zeros((NC, NC), dtype=int)
    for row in csv.DictReader(open(oof)):
        t, p = int(row["true"]), int(row["pred"])
        cm[t, p] += 1
    return cm


def build_cm_single(name):
    """Baca file compare_architectures OOF (perfold) dan bangun confusion matrix single-stage.

    File compare_<name>_perfold.csv tidak berisi prediksi per sel, jadi untuk single-stage
    kita butuh file prediksi mentah. Karena belum ada, skrip ini membaca file
    results/compare/<name>_perclass.csv dan merekonstruksi CM diagonal + off-diagonal
    dari P/R per kelas sebagai ESTIMASI (bukan CM sebenarnya).

    Untuk CM sebenarnya, jalankan dulu:
        python src/eval/export_single_stage_preds.py --config configs/compare_s0.yaml
    lalu jalankan skrip ini lagi.
    """
    pred_file = ROOT / "results" / "compare" / f"{name}_single_preds.csv"
    if pred_file.exists():
        print(f"Membaca prediksi mentah single-stage dari {pred_file.name}")
        cm = np.zeros((NC, NC), dtype=int)
        for row in csv.DictReader(open(pred_file)):
            t, p = int(row["true"]), int(row["pred"])
            cm[t, p] += 1
        return cm, False  # CM sebenarnya

    # Fallback: estimasi dari per-class P/R
    print("PERINGATAN: prediksi mentah single-stage belum ada.")
    print("Menggunakan estimasi dari per-class P/R — CM ini TIDAK AKURAT untuk off-diagonal.")
    print("Jalankan export_single_stage_preds.py untuk CM sebenarnya.")
    pc = ROOT / "results" / "compare" / f"{name}_perclass.csv"
    if not pc.exists():
        raise FileNotFoundError(f"Tidak ada {pc}.")
    cm = np.zeros((NC, NC), dtype=float)
    class_map = {n: i for i, n in enumerate(CLASS_NAMES)}
    for row in csv.DictReader(open(pc)):
        c = class_map.get(row["kelas"])
        if c is None:
            continue
        sup = float(row["support"])
        rec = float(row["single_stage_R"])
        cm[c, c] = sup * rec  # hanya diagonal yang akurat
    return cm.astype(int), True  # CM estimasi


def plot_cm(cm, title, out_path, short=True):
    labels = SHORT if short else CLASS_NAMES
    n = len(labels)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for ax, data, fmt, ttl in zip(
        axes,
        [cm.astype(float) / cm.sum(1, keepdims=True).clip(min=1), cm],
        [".2f", "d"],
        ["Normalized (recall)", "Raw count"],
    ):
        im = ax.imshow(data if ttl.startswith("N") else data.astype(float),
                       cmap="Blues", vmin=0, vmax=1 if ttl.startswith("N") else None)
        ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("True", fontsize=10)
        ax.set_title(f"{title}\n{ttl}", fontsize=11)
        thresh = (data.max() / 2) if ttl.startswith("N") else (data.max() / 2)
        for i in range(n):
            for j in range(n):
                val = f"{data[i,j]:{fmt}}" if data[i,j] > 0 else ""
                color = "white" if (data[i, j] / (data.max() or 1)) > 0.5 else "black"
                ax.text(j, i, val, ha="center", va="center", fontsize=7, color=color)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    sup = cm.sum(1)
    acc = np.diag(cm).sum() / cm.sum()
    nc_present = (sup > 0).sum()
    rec = np.divide(np.diag(cm).astype(float), sup, where=sup > 0, out=np.zeros(n))
    bal_acc = rec[sup > 0].mean()
    fig.suptitle(f"Accuracy: {acc:.3f} | Balanced Accuracy: {bal_acc:.3f} | Total sel: {cm.sum():,}",
                 fontsize=10, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Disimpan: {out_path}")

    # Ringkasan kelas bermasalah
    print("\nKelas dengan recall terendah:")
    order = np.argsort(rec)
    for i in order[:5]:
        if sup[i] > 0:
            pred_top = np.argsort(-cm[i])[:2]
            wrong = [(labels[p], cm[i, p]) for p in pred_top if p != i and cm[i, p] > 0]
            wrong_str = ", ".join(f"{n} ({v})" for n, v in wrong) if wrong else "-"
            print(f"  {labels[i]:<14} recall={rec[i]:.3f} (n={sup[i]}) | sering salah jadi: {wrong_str}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["stage2", "single_stage"], required=True)
    ap.add_argument("--name", required=True, help="nama eksperimen, mis. gtjitter_w96_s224_ls01_s0")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")

    if args.model == "stage2":
        cm = build_cm_stage2(args.name)
        out = FIG_DIR / f"cm_stage2_{args.name}.png"
        plot_cm(cm, f"Stage 2: {args.name}", out)
    else:
        cm, estimated = build_cm_single(args.name)
        suffix = "_estimated" if estimated else ""
        out = FIG_DIR / f"cm_single_stage_{args.name}{suffix}.png"
        title = f"Single-stage MTL: {args.name}" + (" [ESTIMASI]" if estimated else "")
        plot_cm(cm, title, out)
        if estimated:
            print("\nUntuk CM sebenarnya, jalankan dulu:")
            print("  python src/eval/export_single_stage_preds.py --config configs/compare_s0.yaml")


if __name__ == "__main__":
    main()
