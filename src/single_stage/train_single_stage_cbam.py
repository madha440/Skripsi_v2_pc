"""Single-stage MTL + CBAM (key config `cbam`: none | neck), memakai train_single_stage.py tanpa mengubahnya.

    python src/single_stage/train_single_stage_cbam.py --config configs/single_stage_mtl_cbam_neck.yaml --folds 0 --epochs 2 --name smoke_cbam_neck
    python src/single_stage/train_single_stage_cbam.py --config configs/single_stage_mtl_cbam_neck.yaml

cbam: neck memasang CBAM (channel avg+max MLP reduction 2, spatial 7x7) setelah keluaran C3k2 P3/P4/P5 pada neck,
yaitu layer yang menjadi masukan head segmentasi (head.f), kanal 64/128/256 pada YOLO11n.

Urutan pemasangan di get_model (penting untuk bobot):
  1. super().get_model: model dasar + bobot pretrained (training baru) + menara klasifikasi (cls_head).
  2. CBAM dibungkus SESUDAH bobot dasar dimuat, supaya nama kunci pretrained (model.16.*) masih cocok.
     Dicek: bobot layer C3k2 sesudah dibungkus identik dengan bobot pretrained.
  3. Saat resume: setelah struktur lengkap (CBAM + menara) terbentuk, seluruh state_dict checkpoint dimuat
     dengan assert tidak ada missing/unexpected key.

Resume: fold yang punya last.pt berisi optimizer (terputus) dilanjutkan dengan resume=True SEBELUM main()
asli dipanggil. Catatan: main() asli melewati training bila best.pt ada, padahal best.pt sudah ada sejak
epoch awal; tanpa langkah resume ini fold yang terputus akan langsung dievaluasi dari bobot parsial.

Checkpoint mem-pickle kelas cbam_modules.CBAMWrap: memuatnya di tempat lain butuh src/single_stage di sys.path.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import train_single_stage as T  # noqa: E402
from cbam_modules import CBAMWrap  # noqa: E402

ROOT = T.ROOT
_orig_make_trainer = T.make_trainer
EXPECTED_CH = {"yolo11n": (64, 128, 256)}


def add_cbam_neck(model, reduction=2):
    head = model.model[-1]
    idxs = list(head.f)  # layer yang menjadi masukan head: P3, P4, P5
    chans = []
    for i in idxs:
        layer = model.model[i]
        assert layer.type.endswith("C3k2"), f"layer {i} bukan C3k2 ({layer.type}); struktur model tidak sesuai"
        chans.append(layer.cv2.conv.out_channels)
    names = []
    for i, c in zip(idxs, chans):
        model.model[i] = CBAMWrap(model.model[i], c, reduction)
        names.append(f"model.{i} (C3k2, {c} kanal)")
    return idxs, chans, names


def make_trainer_cbam(cfg):
    Base = _orig_make_trainer(cfg)
    mode = str(cfg.get("cbam", "none")).lower()
    if mode not in ("none", "neck"):
        raise NotImplementedError(f"cbam: {mode!r} belum diimplementasikan (tersedia: none, neck)")

    class CBAMTrainer(Base):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            if mode == "none":
                return model
            resume = bool(getattr(self, "resume", False))
            ref = None
            if weights is not None and not resume:  # bobot pretrained (training baru) sebelum pembungkusan
                ref = {k: v.detach().clone() for k, v in weights.float().state_dict().items() if k.startswith("model.")}
            idxs, chans, names = add_cbam_neck(model)
            n_cbam = sum(p.numel() for n, p in model.named_parameters() if ".cbam." in n)
            print(f"[CBAM] mode neck terpasang di: {', '.join(names)} | parameter CBAM +{n_cbam:,}", flush=True)
            if ref is not None:  # bobot pretrained pada layer terbungkus harus tetap utuh
                bad, checked = [], 0
                sd = model.state_dict()
                for i in idxs:
                    for k, v in ref.items():
                        if k.startswith(f"model.{i}."):
                            k2 = f"model.{i}.m." + k[len(f"model.{i}."):]
                            checked += 1
                            if k2 not in sd or not torch.equal(sd[k2].float().cpu(), v.cpu()):
                                bad.append(k2)
                assert checked > 0 and not bad, f"bobot pretrained rusak setelah pembungkusan CBAM: {bad[:5]} (dicek {checked})"
                print(f"[CBAM] bobot pretrained utuh pada {checked} tensor layer terbungkus", flush=True)
            if resume and weights is not None:  # struktur lengkap sudah ada: muat seluruh bobot checkpoint
                res = model.load_state_dict(weights.float().state_dict(), strict=False)
                print(f"[CBAM] resume: bobot penuh dimuat | missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}", flush=True)
                assert not res.missing_keys and not res.unexpected_keys, res
            return model

    return CBAMTrainer


def resume_interrupted(args):
    """Lanjutkan fold yang terputus (last.pt masih berisi optimizer) sebelum main() asli berjalan."""
    from ultralytics import YOLO

    cfg = yaml.safe_load(open(args.config))
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.name:
        cfg["name"] = args.name
    folds = args.folds if args.folds else list(range(cfg["n_folds"]))
    out_dir = ROOT / "runs" / "single_stage" / cfg["name"]
    T.install_weighted_bce()
    print(f"[CBAM] weighted BCE patch terpasang={getattr(__import__('ultralytics.utils.loss', fromlist=['x']).v8SegmentationLoss, '_mtl_patched', False)} "
          f"| cbam={cfg.get('cbam', 'none')}", flush=True)
    for k in folds:
        last = out_dir / f"fold_{k}" / "weights" / "last.pt"
        if args.force or not last.exists():
            continue
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck.get("optimizer") is None or ck.get("epoch", -1) < 0:
            continue  # sudah selesai
        data = ROOT / cfg["folds_dir"] / f"fold_{k}" / "data.yaml"
        ynames = yaml.safe_load(open(data))["names"]
        n = len(ynames)
        counts = T.cell_counts(data.parent / "train.txt", n)
        w = np.minimum((counts.max() / np.maximum(counts, 1)) ** cfg.get("class_weight_power", 0.5), cfg.get("class_weight_max", 10.0))
        T.STATE["pos_weight"] = [float(x) for x in w] if cfg.get("weighted_loss", True) else None
        print(f"[CBAM] fold {k}: terputus di epoch {ck['epoch'] + 1}, resume dari last.pt", flush=True)
        del ck
        Trainer = make_trainer_cbam(cfg)
        YOLO(str(last)).train(resume=True, trainer=Trainer, workers=cfg["workers"], batch=cfg["batch"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--name")
    ap.add_argument("--force", action="store_true")
    a, _ = ap.parse_known_args()
    cfg0 = yaml.safe_load(open(a.config))
    make_trainer_cbam(cfg0)  # validasi nilai cbam lebih awal
    resume_interrupted(a)
    T.make_trainer = make_trainer_cbam
    T.main()
