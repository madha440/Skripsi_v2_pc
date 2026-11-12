"""Modul CBAM untuk single-stage YOLO11-seg.

Dipisah dari skrip training supaya checkpoint (.pt) yang di-pickle merujuk ke `cbam_modules.CBAMWrap`
(bukan `__main__`), sehingga bisa dimuat ulang dari skrip lain selama src/single_stage ada di sys.path.

CBAM standar (Woo et al., 2018):
  channel attention : MLP bersama (reduction r) pada avg-pool dan max-pool global, dijumlah, sigmoid
  spatial attention : konv 7x7 pada gabungan kanal [mean, max] sepanjang sumbu kanal, sigmoid
"""
import torch
import torch.nn as nn


class CBAMBlock(nn.Module):
    def __init__(self, c: int, reduction: int = 2, kernel: int = 7):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(c, c // reduction, 1, bias=True), nn.ReLU(inplace=True), nn.Conv2d(c // reduction, c, 1, bias=True)
        )
        self.spatial = nn.Conv2d(2, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, x):
        ca = torch.sigmoid(self.mlp(torch.mean(x, dim=(2, 3), keepdim=True)) + self.mlp(torch.amax(x, dim=(2, 3), keepdim=True)))
        x = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([torch.mean(x, dim=1, keepdim=True), torch.amax(x, dim=1, keepdim=True)], dim=1)))
        return x * sa


class CBAMWrap(nn.Module):
    """Bungkus satu layer Ultralytics: keluaran = CBAM(layer(x)).

    Atribut f, i, type, np layer asli dipertahankan supaya _predict_once, fuse, dan ringkasan model tetap benar.
    Bobot layer asli ada di `self.m` (kunci state_dict: model.<i>.m.*), CBAM di `self.cbam`.
    """

    def __init__(self, layer: nn.Module, c: int, reduction: int = 2):
        super().__init__()
        self.m = layer
        self.cbam = CBAMBlock(c, reduction)
        self.f, self.i, self.type = layer.f, layer.i, layer.type
        self.np = getattr(layer, "np", 0) + sum(p.numel() for p in self.cbam.parameters())

    def forward(self, x):
        return self.cbam(self.m(x))
