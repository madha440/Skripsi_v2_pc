"""Uji cepat dampak decouple_score (conf Stage 1 vs conf*prob Stage 2) pada cache 5-fold yang sudah ada."""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))
import compare_architectures as ca  # noqa: E402


def main():
    grid = np.arange(0.05, 0.951, 0.05)
    for cname in ("compare_c12_B1_s0", "compare_c12_B1_s1"):
        print(f"=== {cname} ===")
        for skey in ("score", "conf"):
            cnt = []
            taus = []
            for k in range(5):
                p = ROOT / "runs" / "compare" / cname / f"fold_{k}.pkl"
                d = pickle.load(open(p, "rb"))
                tau, _ = ca.choose_tau(d["two_stage"]["val"], grid, 12, 0.5, score_key=skey)
                taus.append(round(tau, 2))
                cnt.append(np.stack([ca.counts_at(im, tau, 12, 0.5, score_key=skey) for im in d["two_stage"]["test"]]))
            s = ca.summarize(np.concatenate(cnt).sum(0), 12)
            print(
                f"  two_stage ({skey:<5}) taus={taus} | "
                f"det_P={s['det_precision']:.4f} det_R={s['det_recall']:.4f} det_F1={s['det_f1']:.4f} | "
                f"e2e_bal_acc={s['e2e_bal_acc']:.4f} e2e_macro_f1={s['e2e_macro_f1']:.4f} "
                f"e2e_weighted_f1={s['e2e_weighted_f1']:.4f}"
            )


if __name__ == "__main__":
    main()
