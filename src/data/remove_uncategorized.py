"""Hapus kelas Uncategorized dari label YOLO dan petakan ulang indeks kelas.

Pemakaian (dari folder project, mis. skripsi_tal_v2):
    python -I src/data/remove_uncategorized.py --root data/chula_v8 --dry-run
    python -I src/data/remove_uncategorized.py --root data/chula_v8

Yang dilakukan:
  1. Mencari semua data.yaml / *.yaml di bawah --root, mengambil daftar nama kelas.
  2. Mencari semua label *.txt di folder bernama "labels" (kecuali folder backup).
  3. Menghapus baris berkelas Uncategorized, memetakan ulang indeks kelas.
  4. Menyalin file label asli ke <root>/_uncategorized_backup/ sebelum diubah.
  5. Menulis ulang names dan nc di yaml.
Aman dijalankan ulang: berhenti jika yaml sudah tanpa Uncategorized.
"""
import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

TARGET = "uncategorized"
BACKUP = "_uncategorized_backup"
SKIP_DIRS = {BACKUP, "_box_backup"}


def names_of(cfg):
    names = cfg.get("names")
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=int)]
    return list(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = Path(args.root).resolve()

    yamls = [p for p in root.rglob("*.y*ml")
             if not (set(p.relative_to(root).parts) & SKIP_DIRS)]
    if not yamls:
        sys.exit("Tidak ada file yaml di bawah root.")
    ref_names = None
    for p in yamls:
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or "names" not in cfg:
            continue
        nm = names_of(cfg)
        if ref_names is None:
            ref_names = nm
        elif nm != ref_names:
            sys.exit(f"Daftar kelas di {p} berbeda dari yaml lain, hentikan.")
    if ref_names is None:
        sys.exit("Tidak ada yaml dengan kunci names.")

    low = [n.lower() for n in ref_names]
    if TARGET not in low:
        sys.exit("Uncategorized sudah tidak ada di yaml. Tidak ada yang dilakukan.")
    drop = low.index(TARGET)
    new_names = [n for i, n in enumerate(ref_names) if i != drop]
    remap = {i: (i if i < drop else i - 1) for i in range(len(ref_names)) if i != drop}
    print(f"Kelas ({len(ref_names)}): {ref_names}")
    print(f"Indeks Uncategorized: {drop}. Kelas baru: {len(new_names)}")

    seen, removed, kept, files_changed = set(), Counter(), Counter(), 0
    for f in sorted(root.rglob("*.txt")):
        if f.parent.name != "labels" or (set(f.relative_to(root).parts) & SKIP_DIRS):
            continue
        real = f.resolve()
        if real in seen:
            continue
        seen.add(real)
        out, changed = [], False
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            c = int(float(parts[0]))
            if c == drop:
                removed[ref_names[c]] += 1
                changed = True
                continue
            kept[c] += 1
            if remap[c] != c:
                changed = True
            out.append(" ".join([str(remap[c])] + parts[1:]))
        if changed:
            files_changed += 1
            if not args.dry_run:
                dst = root / BACKUP / f.relative_to(root)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    shutil.copy2(f, dst)
                f.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")

    print(f"File label diperiksa: {len(seen)}, file diubah: {files_changed}")
    print(f"Baris Uncategorized dihapus: {sum(removed.values())}")
    print(f"Baris tersisa: {sum(kept.values())}")

    if args.dry_run:
        print("DRY RUN: tidak ada yang ditulis.")
        return
    for p in yamls:
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or "names" not in cfg:
            continue
        backup = root / BACKUP / p.relative_to(root)
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copy2(p, backup)
        cfg["names"] = new_names
        if "nc" in cfg:
            cfg["nc"] = len(new_names)
        p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print("Selesai. Yaml dan label diperbarui, original ada di", root / BACKUP)


if __name__ == "__main__":
    main()
