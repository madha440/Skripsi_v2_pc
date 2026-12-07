"""Ringkas hasil bench.sh menjadi CSV. Hanya pustaka standar Python.

Jalankan dari ~/fadhilr_skripsi:
    python parse_bench.py                     # results/bench (FP16)
    python parse_bench.py results/bench_fp32  # FP32

Keluaran:
    results/bench/summary_runs.csv   satu baris per engine per sesi
    results/bench/summary.csv        rata-rata dan simpangan baku antar sesi per engine

Catatan istilah trtexec:
    GPU Compute Time  waktu eksekusi engine di GPU saja (tanpa salin data host<->device)
    Latency           waktu host: H2D + GPU compute + D2H
    Throughput (qps)  jumlah inferensi per detik; dikali batch = gambar (atau sel) per detik
Semua angka di sini hanya inferensi model. Pra-proses, NMS, crop, dan pasca-proses
pipeline two-stage belum termasuk (diukur terpisah).
"""
import csv
import re
import statistics as st
from pathlib import Path

import sys

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/bench")
KV = re.compile(r"(min|max|mean|median|percentile\(95%\)|percentile\(99%\))\s*=\s*([\d.]+)\s*ms")
RAIL = re.compile(r"\b([A-Z0-9_]+) (\d+)mW/(\d+)mW")
RAM = re.compile(r"RAM (\d+)/(\d+)MB")


def stats_line(log, key):
    for line in log.splitlines():
        if f"] {key}: min" in line or line.strip().startswith(f"{key}: min"):
            d = dict(KV.findall(line))
            return {k.replace("percentile(99%)", "p99").replace("percentile(95%)", "p95"): float(v) for k, v in d.items()}
    return {}


def tegra(path):
    ram, rails = [], {}
    if not path.exists():
        return ram, rails
    for line in path.read_text(errors="ignore").splitlines():
        m = RAM.search(line)
        if m:
            ram.append(int(m.group(1)))
        for name, cur, _avg in RAIL.findall(line):
            rails.setdefault(name, []).append(int(cur))
    return ram, rails


def batch_of(name):
    return int(re.search(r"_b(\d+)(?:_fp32|_int8)?$", name).group(1))


rows = []
for log_path in sorted(OUT.glob("*_r[0-9].log")):
    tag = log_path.stem
    engine, run = tag.rsplit("_r", 1)
    log = log_path.read_text(errors="ignore")
    m = re.search(r"Throughput:\s*([\d.]+)\s*qps", log)
    if not m:
        print(f"[peringatan] {tag}: tidak ada Throughput, sesi dilewati")
        continue
    qps = float(m.group(1))
    gpu = stats_line(log, "GPU Compute Time")
    lat = stats_line(log, "Latency")
    ram_idle, _ = tegra(OUT / f"{tag}_idle.tegra")
    ram_run, rails = tegra(OUT / f"{tag}_run.tegra")
    b = batch_of(engine)
    row = {
        "engine": engine, "run": int(run), "batch": b,
        "throughput_qps": qps, "throughput_items_per_s": qps * b,
        "gpu_mean_ms": gpu.get("mean"), "gpu_median_ms": gpu.get("median"),
        "gpu_p95_ms": gpu.get("p95"), "gpu_p99_ms": gpu.get("p99"),
        "lat_mean_ms": lat.get("mean"), "lat_median_ms": lat.get("median"),
        "lat_p95_ms": lat.get("p95"), "lat_p99_ms": lat.get("p99"),
        "gpu_mean_per_item_ms": gpu["mean"] / b if gpu.get("mean") else None,
        "ram_idle_MB": st.median(ram_idle) if ram_idle else None,
        "ram_peak_MB": max(ram_run) if ram_run else None,
    }
    if ram_idle and ram_run:
        row["ram_delta_MB"] = max(ram_run) - st.median(ram_idle)
    for name, vals in rails.items():
        if vals:
            row[f"power_{name}_mean_mW"] = round(st.mean(vals), 1)
    rows.append(row)

if not rows:
    raise SystemExit("Tidak ada log di results/bench. Jalankan bench.sh dulu.")

cols = []
for r in rows:
    for k in r:
        if k not in cols:
            cols.append(k)
with open(OUT / "summary_runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

num_cols = [c for c in cols if c not in ("engine", "run", "batch")]
summary = []
for engine in dict.fromkeys(r["engine"] for r in rows):
    rs = [r for r in rows if r["engine"] == engine]
    s = {"engine": engine, "batch": rs[0]["batch"], "n_runs": len(rs)}
    for c in num_cols:
        v = [r[c] for r in rs if r.get(c) is not None]
        if v:
            s[f"{c}_mean"] = round(st.mean(v), 4)
            s[f"{c}_sd"] = round(st.stdev(v), 4) if len(v) > 1 else 0.0
    summary.append(s)

scols = []
for s in summary:
    for k in s:
        if k not in scols:
            scols.append(k)
with open(OUT / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=scols)
    w.writeheader()
    w.writerows(summary)

print(f"{'engine':<20}{'n':>3}{'GPU mean ms':>14}{'GPU p99 ms':>12}{'Lat mean ms':>13}"
      f"{'item/s':>10}{'dRAM MB':>9}")
for s in summary:
    def g(k):
        return s.get(f"{k}_mean")
    def fmt(v, p=2):
        return f"{v:.{p}f}" if v is not None else "-"
    print(f"{s['engine']:<20}{s['n_runs']:>3}"
          f"{fmt(g('gpu_mean_ms')):>9} ±{fmt(s.get('gpu_mean_ms_sd'), 2):<4}"
          f"{fmt(g('gpu_p99_ms')):>10}{fmt(g('lat_mean_ms')):>13}"
          f"{fmt(g('throughput_items_per_s'), 1):>10}{fmt(g('ram_delta_MB'), 0):>9}")

by = {s["engine"]: s for s in summary}
SUF = next((x for x in ("_fp32", "_int8") if any(k.endswith(x) for k in by)), "")
by = {k[:len(k) - len(SUF)] if SUF and k.endswith(SUF) else k: v for k, v in by.items()}
if "stage1_c12_b1" in by and "stage2_c12_b80" in by:
    a = by["stage1_c12_b1"]["gpu_mean_ms_mean"]
    b = by["stage2_c12_b80"]["gpu_mean_ms_mean"]
    print(f"\nPerkiraan two-stage per gambar (GPU saja, Stage 1 b1 + Stage 2 b80): {a + b:.2f} ms")
    if "single_c12_b1" in by:
        print(f"Single-stage per gambar (GPU saja, b1): {by['single_c12_b1']['gpu_mean_ms_mean']:.2f} ms")
    print("Belum termasuk pra-proses, NMS, crop, dan pasca-proses.")
print(f"\nCSV: {OUT/'summary_runs.csv'} dan {OUT/'summary.csv'}")
