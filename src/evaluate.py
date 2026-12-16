"""src/evaluate.py - MAE/RMSE, bootstrap CI (blok hari), dan kunci Test set (dibuka satu kali)."""
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch


@torch.no_grad()
def predict(model, w, bs=2048):
    model.eval()
    P, Y = [], []
    for i in range(0, len(w), bs):
        ids = torch.arange(i, min(i + bs, len(w)), device=w.fd.device)
        x, c, y = w.batch(ids)
        P.append(model(x, c).cpu())
        Y.append(y.cpu())
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def err_arrays(model, w):
    """Galat per window (satuan MW), hanya pada jam target asli (bukan imputasi)."""
    p, y = predict(model, w)
    valid = w.target_valid()
    ymw = w.fd.to_mw(y)
    e = (w.fd.to_mw(p) - ymw) * valid
    return {"ae": np.abs(e).sum(1), "se": (e ** 2).sum(1),
            "ape": (np.abs(e) / np.maximum(ymw, 1e-6)).sum(1) * 100.0, "cnt": valid.sum(1)}


def point_metrics(e):
    n = e["cnt"].sum()
    return float(e["ae"].sum() / n), float(np.sqrt(e["se"].sum() / n))


def metrics_on(model, w):
    return point_metrics(err_arrays(model, w))


def bootstrap_summary(errs, ref="dlinear", n_boot=2000, block=7, seed=0, alpha=0.05):
    """errs: {model: [err_arrays per seed]}. Bootstrap blok-hari (window yang sama untuk semua model,
    sehingga selisih antar-model berpasangan). Metrik = rata-rata antar-seed."""
    cnt = next(iter(errs.values()))[0]["cnt"]
    D = len(cnt)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(D / block))
    starts = rng.integers(0, max(D - block, 0) + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :D]
    cb, N = cnt[idx].sum(1), cnt.sum()
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    rows, boots = [], {}
    for m, lst in errs.items():
        ae, se, ape = (np.stack([e[k] for e in lst]) for k in ("ae", "se", "ape"))
        mae_s, rmse_s = ae.sum(1) / N, np.sqrt(se.sum(1) / N)
        b_mae = (ae[:, idx].sum(2) / cb).mean(0)
        b_rmse = np.sqrt(se[:, idx].sum(2) / cb).mean(0)
        boots[m] = (b_mae, b_rmse)
        S = len(lst)
        rows.append({"model": m, "n_seed": S, "n_hari": D,
                     "mae_mean": mae_s.mean(), "mae_std": mae_s.std(ddof=1) if S > 1 else 0.0,
                     "mae_ci_low": np.percentile(b_mae, lo), "mae_ci_high": np.percentile(b_mae, hi),
                     "rmse_mean": rmse_s.mean(), "rmse_std": rmse_s.std(ddof=1) if S > 1 else 0.0,
                     "rmse_ci_low": np.percentile(b_rmse, lo), "rmse_ci_high": np.percentile(b_rmse, hi),
                     "mape_pct": float((ape.sum(1) / N).mean())})
    df = pd.DataFrame(rows)
    if ref in boots:
        for k, name in ((0, "mae"), (1, "rmse")):
            d_lo, d_hi, d_mean, p_better = [], [], [], []
            for m in df["model"]:
                diff = boots[m][k] - boots[ref][k]
                d_mean.append(diff.mean()); d_lo.append(np.percentile(diff, lo))
                d_hi.append(np.percentile(diff, hi)); p_better.append(float((diff < 0).mean()))
            df[f"d_{name}_vs_{ref}"], df[f"d_{name}_ci_low"] = d_mean, d_lo
            df[f"d_{name}_ci_high"], df[f"p_{name}_lebih_baik_dari_{ref}"] = d_hi, p_better
    return df


def evaluate_group(fd, lo, hi, models, ref="dlinear", n_boot=2000, block=7, seed=0):
    """models: {nama: [model per seed]}. Origin prakiraan tiap hari pukul 00:00 pada [lo, hi)."""
    w = fd.windows(lo, hi, stride=24, midnight=True)
    errs = {m: [err_arrays(mod, w) for mod in lst] for m, lst in models.items()}
    return bootstrap_summary(errs, ref, n_boot, block, seed), errs


class TestLock:
    """Test set hanya boleh dibuka satu kali. Pembukaan ulang harus eksplisit dan tercatat."""

    def __init__(self, path):
        self.path = path

    def state(self):
        return json.load(open(self.path)) if os.path.exists(self.path) else None

    def _save(self, st):
        json.dump(st, open(self.path, "w"), indent=2)

    def start(self):
        st = self.state() or {"n_dibuka": 0}
        st.update(status="started", n_dibuka=st["n_dibuka"] + 1,
                  waktu_buka=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self._save(st)

    def finish(self):
        st = self.state()
        st.update(status="done", waktu_selesai=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self._save(st)
