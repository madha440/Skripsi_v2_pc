"""Single-stage MTL dengan Focal Weighted BCE pada cabang klasifikasi (Fase 3B), tanpa mengubah train_single_stage.py.

    python src/single_stage/train_single_stage_focal.py --config configs/single_stage_mtl_c12_B6_aug.yaml --folds 0 --epochs 2 --name smoke_focal
"""
import argparse
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_single_stage as T  # noqa: E402


def install_focal_bce(gamma: float):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import ultralytics.utils.loss as L

    class FocalBCEWithLogits(nn.Module):
        def __init__(self, pos_weight, gamma_val):
            super().__init__()
            self.register_buffer("pos_weight", pos_weight)
            self.gamma = gamma_val

        def forward(self, logits, targets):
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=self.pos_weight)
            p = torch.sigmoid(logits)
            pt = p * targets + (1.0 - p) * (1.0 - targets)
            return ((1.0 - pt).clamp(min=1e-6) ** self.gamma) * bce

    orig_init = L.v8SegmentationLoss.__init__

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        w = T.STATE["pos_weight"]
        pw = torch.tensor(w, dtype=torch.float32, device=self.device) if w is not None else None
        self.bce = FocalBCEWithLogits(pw, gamma).to(self.device)
        print(f"[MTL-FOCAL] FocalBCE aktif: gamma={gamma}, pos_weight={'ya' if pw is not None else 'tidak'}", flush=True)

    L.v8SegmentationLoss.__init__ = patched_init
    setattr(L.v8SegmentationLoss, "_mtl_patched", True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a, _ = ap.parse_known_args()
    cfg = yaml.safe_load(open(a.config))
    gamma = float(cfg.get("focal_gamma", 1.5))
    install_focal_bce(gamma)
    T.main()
