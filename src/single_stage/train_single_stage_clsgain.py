"""Single-stage MTL dengan gain loss klasifikasi diatur lewat config (train_args.cls), tanpa mengubah train_single_stage.py.

    python src/single_stage/train_single_stage_clsgain.py --config configs/single_stage_mtl_clsgain_a.yaml --folds 0 --epochs 2 --name smoke_clsgain_a

Jalur gain: Ultralytics v8DetectionLoss.get_assigned_targets_and_loss -> loss[1] *= self.hyp.cls (self.hyp = model.args = argumen training).
Default hyp.cls = 0.5 (baseline configs/single_stage_mtl.yaml, train_args kosong). Skrip ini hanya memasang pemeriksaan:
  * mencetak nilai efektif hyp.cls (dan gain box/dfl) saat criterion dibuat;
  * assert hyp.cls == train_args.cls pada config (atau 0.5 bila kosong), sehingga gain yang tidak terpakai menghentikan training.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import argparse  # noqa: E402

import yaml  # noqa: E402

import train_single_stage as T  # noqa: E402
import ultralytics.utils.loss as L  # noqa: E402

DEFAULT_CLS = 0.5

def _expected_cls():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a, _ = ap.parse_known_args()
    cfg = yaml.safe_load(open(a.config))
    return float((cfg.get("train_args") or {}).get("cls", DEFAULT_CLS))


EXPECTED = _expected_cls()

_orig_init = L.v8SegmentationLoss.__init__


def _init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    cls_gain, box_gain, dfl_gain = float(self.hyp.cls), float(self.hyp.box), float(self.hyp.dfl)
    print(f"[CLSGAIN] gain efektif: cls={cls_gain} (config={EXPECTED}, baseline={DEFAULT_CLS}, kelipatan={cls_gain / DEFAULT_CLS:g}x) "
          f"| box={box_gain} dfl={dfl_gain}", flush=True)
    assert cls_gain == EXPECTED, f"hyp.cls={cls_gain} tidak sama dengan config {EXPECTED}"


L.v8SegmentationLoss.__init__ = _init

# ----------------------------------------------------------------------------- resume
# train_single_stage.MTLTrainer.get_model memuat bobot SEBELUM menara klasifikasi dipasang, sehingga pada resume
# kunci menara tidak termuat. Trainer di bawah memuat ulang seluruh state_dict checkpoint setelah struktur lengkap,
# dengan assert tidak ada missing/unexpected key (pola yang sama dengan wrapper CBAM).
_orig_make_trainer = T.make_trainer


def make_trainer_resume(cfg):
    Base = _orig_make_trainer(cfg)

    class ResumeTrainer(Base):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            if getattr(self, "resume", False) and weights is not None:
                res = model.load_state_dict(weights.float().state_dict(), strict=False)
                print(f"[CLSGAIN] resume: bobot penuh dimuat | missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}", flush=True)
                assert not res.missing_keys and not res.unexpected_keys, res
            return model

    return ResumeTrainer


def resume_interrupted(args):
    """Lanjutkan fold yang terputus (last.pt masih berisi optimizer) sebelum main() asli berjalan.

    main() asli melewati training bila best.pt ada (padahal best.pt ada sejak epoch awal), jadi tanpa langkah ini
    fold yang terputus langsung dievaluasi dari bobot parsial."""
    import numpy as np
    import torch
    from ultralytics import YOLO

    cfg = yaml.safe_load(open(args.config))
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.name:
        cfg["name"] = args.name
    folds = args.folds if args.folds else list(range(cfg["n_folds"]))
    out_dir = T.ROOT / "runs" / "single_stage" / cfg["name"]
    T.install_weighted_bce()
    for k in folds:
        last = out_dir / f"fold_{k}" / "weights" / "last.pt"
        if args.force or not last.exists():
            continue
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck.get("optimizer") is None or ck.get("epoch", -1) < 0:
            continue  # sudah selesai
        data = T.ROOT / cfg["folds_dir"] / f"fold_{k}" / "data.yaml"
        n = len(yaml.safe_load(open(data))["names"])
        counts = T.cell_counts(data.parent / "train.txt", n)
        w = np.minimum((counts.max() / np.maximum(counts, 1)) ** cfg.get("class_weight_power", 0.5), cfg.get("class_weight_max", 10.0))
        T.STATE["pos_weight"] = [float(x) for x in w] if cfg.get("weighted_loss", True) else None
        print(f"[CLSGAIN] fold {k}: terputus di epoch {ck['epoch'] + 1}, resume dari last.pt (RESUMED)", flush=True)
        del ck
        YOLO(str(last)).train(resume=True, trainer=make_trainer_resume(cfg), workers=cfg["workers"], batch=cfg["batch"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--name")
    ap.add_argument("--force", action="store_true")
    a, _ = ap.parse_known_args()
    resume_interrupted(a)
    T.make_trainer = make_trainer_resume
    T.main()
