"""Tambahkan pra-proses Stage 2 ke dalam graf ONNX supaya dijalankan di GPU oleh TensorRT.

Input baru  : "win"  float32 (batch, 96, 96, 3), RGB 0-255 (jendela crop mentah, belum dinormalisasi)
Di dalam graf: Transpose -> (x - mean*255) / (std*255) -> Resize bilinear half_pixel ke 224x224 -> MobileNetV3-Small
Output      : "logits" (batch, 12), sama dengan model asli

Normalisasi dilakukan sebelum resize: normalisasi bersifat afin per kanal dan bobot bilinear berjumlah 1,
jadi hasilnya sama dengan resize lalu normalisasi. Ukuran keluaran Resize memakai "sizes" (bukan "scales")
agar tepat 224 piksel.

    python jetson/make_stage2_pre_onnx.py exports/onnx_c12/stage2_c12_s0.onnx exports/onnx_c12/stage2_c12_s0_pre.onnx
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
WIN, S = 96, 224


def main(src, dst):
    m = onnx.load(src)
    g = m.graph
    old = [i for i in g.input if i.name == "input"]
    assert len(old) == 1, "input bernama 'input' tidak ditemukan"
    g.input.remove(old[0])
    g.input.insert(0, helper.make_tensor_value_info("win", TensorProto.FLOAT, ["batch", WIN, WIN, 3]))
    inits = [
        numpy_helper.from_array((MEAN * 255).reshape(1, 3, 1, 1), "pre_mean"),
        numpy_helper.from_array((STD * 255).reshape(1, 3, 1, 1), "pre_std"),
        numpy_helper.from_array(np.array([0], np.int64), "pre_s0"),
        numpy_helper.from_array(np.array([2], np.int64), "pre_s2"),
        numpy_helper.from_array(np.array([S, S], np.int64), "pre_hw"),
    ]
    g.initializer.extend(inits)
    nodes = [
        helper.make_node("Transpose", ["win"], ["pre_t"], perm=[0, 3, 1, 2], name="pre_transpose"),
        helper.make_node("Sub", ["pre_t", "pre_mean"], ["pre_sub"], name="pre_sub"),
        helper.make_node("Div", ["pre_sub", "pre_std"], ["pre_norm"], name="pre_div"),
        helper.make_node("Shape", ["pre_norm"], ["pre_shape"], name="pre_shape"),
        helper.make_node("Slice", ["pre_shape", "pre_s0", "pre_s2"], ["pre_nc"], name="pre_slice"),
        helper.make_node("Concat", ["pre_nc", "pre_hw"], ["pre_sizes"], axis=0, name="pre_concat"),
        helper.make_node("Resize", ["pre_norm", "", "", "pre_sizes"], ["input"], mode="linear",
                         coordinate_transformation_mode="half_pixel", name="pre_resize"),
    ]
    for n in reversed(nodes):
        g.node.insert(0, n)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"OK {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
