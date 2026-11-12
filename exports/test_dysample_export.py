"""Uji ekspor satu blok DySample ke ONNX opset 12 (dan 16 sebagai pembanding).

Hanya uji. Tidak mengubah file project. Keluaran ditulis ke folder tmp yang
diberikan lewat argumen (default: ./tmp_dysample_test).

Pemakaian:
    python test_dysample_export.py [folder_keluaran]

Implementasi DySample di bawah adalah penulisan ulang gaya 'lp' dari kode resmi
(tiny-smart/dysample). Kalau repo resminya tersedia di mesin ini, bandingkan
fungsi sample() dan forward_lp() dengan aslinya sebelum dipakai di training.
"""
import os
import sys
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F


class DySample(nn.Module):
    def __init__(self, in_channels, scale=2, groups=4):
        super().__init__()
        assert in_channels % groups == 0
        self.scale = scale
        self.groups = groups
        out_channels = 2 * groups * scale ** 2
        self.offset = nn.Conv2d(in_channels, out_channels, 1)
        nn.init.normal_(self.offset.weight, std=0.001)
        nn.init.constant_(self.offset.bias, 0.0)
        self.register_buffer("init_pos", self._init_pos())

    def _init_pos(self):
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        return (
            torch.stack(torch.meshgrid([h, h], indexing="ij"))
            .transpose(1, 2)
            .repeat(1, self.groups, 1)
            .reshape(1, -1, 1, 1)
        )

    def sample(self, x, offset):
        B, _, H, W = offset.shape
        offset = offset.view(B, 2, -1, H, W)
        coords_h = torch.arange(H) + 0.5
        coords_w = torch.arange(W) + 0.5
        coords = (
            torch.stack(torch.meshgrid([coords_w, coords_h], indexing="ij"))
            .transpose(1, 2)
            .unsqueeze(1)
            .unsqueeze(0)
            .type(x.dtype)
            .to(x.device)
        )
        normalizer = torch.tensor([W, H], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / normalizer - 1
        coords = (
            F.pixel_shuffle(coords.view(B, -1, H, W), self.scale)
            .view(B, 2, -1, self.scale * H, self.scale * W)
            .permute(0, 2, 3, 4, 1)
            .contiguous()
            .flatten(0, 1)
        )
        return F.grid_sample(
            x.reshape(B * self.groups, -1, H, W),
            coords,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        ).view(B, -1, self.scale * H, self.scale * W)

    def forward(self, x):
        offset = self.offset(x) * 0.25 + self.init_pos
        return self.sample(x, offset)


def try_export(model, x, opset, path):
    try:
        try:
            torch.onnx.export(
                model, x, path, opset_version=opset,
                input_names=["x"], output_names=["y"], dynamo=False,
            )
        except TypeError:
            # torch lama tanpa argumen dynamo: exporter lama sudah default
            torch.onnx.export(
                model, x, path, opset_version=opset,
                input_names=["x"], output_names=["y"],
            )
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"


def inspect_onnx(path):
    try:
        import onnx
    except ImportError:
        return "onnx tidak terpasang, daftar op dilewati"
    m = onnx.load(path)
    ops = sorted({n.op_type for n in m.graph.node})
    return "op: " + ", ".join(ops)


def ort_parity(model, x, path):
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        return "onnxruntime tidak terpasang, uji paritas dilewati"
    try:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        y_onnx = sess.run(None, {"x": x.numpy()})[0]
        with torch.no_grad():
            y_torch = model(x).numpy()
        return f"paritas ORT vs PyTorch: max abs diff = {float(np.abs(y_onnx - y_torch).max()):.2e}"
    except Exception as e:  # noqa: BLE001
        return f"ORT gagal memuat/menjalankan: {type(e).__name__}: {str(e).splitlines()[0]}"


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "tmp_dysample_test"
    os.makedirs(out_dir, exist_ok=True)
    print(f"torch {torch.__version__}")

    C = 64  # kanal contoh setara lapisan neck YOLO11n; ubah bila perlu
    model = DySample(C, scale=2, groups=4).eval()
    x = torch.randn(1, C, 40, 40)
    n_params = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        y = model(x)
    print(f"forward OK: input {tuple(x.shape)} -> output {tuple(y.shape)}, params blok = {n_params}")

    for opset in (12, 16):
        path = os.path.join(out_dir, f"dysample_opset{opset}.onnx")
        ok, err = try_export(model, x, opset, path)
        if ok:
            print(f"RESULT opset {opset}: EKSPOR BERHASIL ({path})")
            print("   ", inspect_onnx(path))
            print("   ", ort_parity(model, x, path))
        else:
            print(f"RESULT opset {opset}: EKSPOR GAGAL -> {err}")

    print("\nCatatan: uji TensorRT 8.2 (JetPack 4.6) hanya bisa dilakukan di Jetson dengan:")
    print("  trtexec --onnx=dysample_opset16.onnx --fp16   (dan opset12 bila berhasil)")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
