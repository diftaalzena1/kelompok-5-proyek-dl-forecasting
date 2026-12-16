"""src/run_all.py - seluruh pipeline dengan satu perintah:
   python src/run_all.py --data_path data/PJME_hourly.csv"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from data import TRAIN_END, VAL_END, FoldData, leakage_checks, load_clean
from evaluate import TestLock, evaluate_group, point_metrics
from models import build_model
from train import cfg_hash, device_name, log_row, run_model, set_seed, sha256_file, write_weights_txt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--external_path", default="data/PJMW_hourly.csv", help="CSV wilayah lain (opsional)")
    p.add_argument("--out_dir", default=None, help="default: '.' (atau 'smoke_out' jika --smoke)")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    p.add_argument("--lookback", type=int, default=168)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--train_stride", type=int, default=1)
    p.add_argument("--candidates", nargs="+", default=["cnn", "gru"])
    p.add_argument("--cv_years", type=int, nargs="*", default=[2015, 2016], help="fold rolling-origin tambahan")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--block_days", type=int, default=7)
    p.add_argument("--no_ablation", action="store_true", help="lewati model utama tanpa fitur kalender")
    p.add_argument("--fresh", action="store_true", help="abaikan checkpoint lama dan latih ulang")
    p.add_argument("--allow_reopen_test", action="store_true", help="izinkan membuka Test set lagi (dicatat)")
    p.add_argument("--smoke", action="store_true", help="uji cepat: data/epoch dikurangi, keluaran ke smoke_out/")
    a = p.parse_args()
    if a.smoke:
        a.epochs, a.patience, a.train_stride, a.n_boot = 2, 2, 24, 200
        a.cv_years = a.cv_years[-1:]
        a.out_dir = a.out_dir or "smoke_out"
    a.out_dir = a.out_dir or "."
    return a


def fold_sets(df_dev, year, cfg, device):
    """Lipatan: Train < 1 Jan `year`, Val = tahun `year`. Data setelah Val tidak ikut dimuat."""
    lo, hi = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
    fd = FoldData(df_dev[df_dev.index < hi], lo, cfg["lookback"], cfg["horizon"], device)
    tr = fd.windows(fd.times[0], lo, stride=cfg["train_stride"])
    return fd, tr, fd.windows(lo, hi, stride=1), fd.windows(lo, hi, stride=24, midnight=True)


def agg(rs):
    m, r = np.array([x["mae"] for x in rs]), np.array([x["rmse"] for x in rs])
    s = lambda v: float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return m.mean(), s(m), r.mean(), s(r)


def main():
    a = parse_args()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = a.out_dir
    P = {"log": os.path.join(out, "runs", "log.csv"), "weights": os.path.join(out, "weights")}
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    os.makedirs(P["weights"], exist_ok=True)
    cfg = dict(lookback=a.lookback, horizon=a.horizon, epochs=a.epochs, patience=a.patience,
               batch_size=a.batch_size, lr=a.lr, wd=a.wd, train_stride=a.train_stride, resume=not a.fresh)
    L, H, seeds = a.lookback, a.horizon, a.seeds
    print(f"Device: {device_name()} | torch {torch.__version__} | out_dir={out} | seeds={seeds}")
    registry = {}  # tag -> run (hanya model berparameter)

    def keep(r):
        if r and r["path"]:
            registry[r["tag"]] = r
        return r

    # ---------------------------------------------------------------- 1. DATA + AUDIT
    print("\n[1/6] Data & audit kebocoran")
    df, rep = load_clean(a.data_path, max_gap=3)
    df_dev = df[df.index < VAL_END]  # Test (2018) SENGAJA tidak dimuat selama eksplorasi/latih/seleksi
    fd, tr_w, va_es, va_rep = fold_sets(df_dev, 2017, cfg, device)
    audit, train_hash = leakage_checks(fd, tr_w, va_es, "val", TRAIN_END, df_dev)
    json.dump(rep, open(os.path.join(out, "runs", "data_report.json"), "w"), indent=2)
    json.dump(audit, open(os.path.join(out, "runs", "leakage_audit.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2))
    print(json.dumps(audit, indent=2))
    if not audit["lulus"]:
        sys.exit("Audit kebocoran GAGAL - pipeline dihentikan.")
    print(f"  window train={len(tr_w)}  val(stride1)={len(va_es)}  val(harian)={len(va_rep)}")

    # ---------------------------------------------------------------- 2. BASELINE NAIF
    print("\n[2/6] Baseline Seasonal Naive (Val 2017)")
    for nm in ("snaive24", "snaive168"):
        run_model(nm, 0, 2017, fd, tr_w, va_es, va_rep, cfg, P, "baseline")

    # ---------------------------------------------------------------- 3. EKSPLORASI (1 seed)
    print(f"\n[3/6] Eksplorasi 1 seed (seed={seeds[0]}): pilih model utama dari Val")
    cand = {}
    for nm in a.candidates:
        r = keep(run_model(nm, seeds[0], 2017, fd, tr_w, va_es, va_rep, cfg, P, "explore"))
        if r:
            cand[nm] = r["best_val_loss"]
    if not cand:
        sys.exit("Semua kandidat model utama gagal.")
    main_name = min(cand, key=cand.get)
    json.dump({"kandidat_best_val_mse_terskala": cand, "dipilih": main_name, "kriteria": "best_val_loss (Val 2017)"},
              open(os.path.join(out, "runs", "model_selection.json"), "w"), indent=2)
    print(f"  Model utama terpilih: {main_name}  {cand}")

    # ---------------------------------------------------------------- 4. FINAL (3 seed)
    print("\n[4/6] Model final, 3 seed (Train 2002-2016, Val 2017)")
    names = ["dlinear", main_name] + ([] if a.no_ablation else [main_name + "_nocal"])
    final = {n: [] for n in names}
    for n in names:
        for s in seeds:
            r = keep(run_model(n, s, 2017, fd, tr_w, va_es, va_rep, cfg, P, "final"))
            if r:
                final[n].append(r)
    write_weights_txt(os.path.join(out, "weights.txt"), list(registry.values()))
    for n in names[:2]:
        if len(final[n]) != len(seeds):
            sys.exit(f"Run final '{n}' tidak lengkap; Test set TIDAK dibuka. Lihat {P['log']}.")
    for n in names:
        m, ms, r, rs = agg(final[n]) if final[n] else (np.nan,) * 4
        print(f"  Val 2017 {n:<12} MAE={m:8.1f}±{ms:6.1f}  RMSE={r:8.1f}±{rs:6.1f}")

    # ---------------------------------------------------------------- 5. ROLLING-ORIGIN CV
    print(f"\n[5/6] Rolling-origin (expanding window), fold Val: {a.cv_years + [2017]}")
    rows = []
    folds = [(y, None) for y in a.cv_years] + [(2017, final)]
    for y, done in folds:
        if done is None:
            fdy, trw, ves, vrep = fold_sets(df_dev, y, cfg, device)
            res = {n: [] for n in ("snaive24", "snaive168", "dlinear", main_name)}
            for n in ("snaive24", "snaive168"):
                res[n].append(run_model(n, 0, y, fdy, trw, ves, vrep, cfg, P, "cv"))
            for n in ("dlinear", main_name):
                for s in seeds:
                    res[n].append(keep(run_model(n, s, y, fdy, trw, ves, vrep, cfg, P, "cv")))
        else:
            res = {n: list(done[n]) for n in ("dlinear", main_name)}
            for n in ("snaive24", "snaive168"):
                res[n] = [run_model(n, 0, 2017, fd, tr_w, va_es, va_rep, cfg, P, "cv")]
        for n, rs in res.items():
            rs = [x for x in rs if x]
            if rs:
                m, ms, r, rsd = agg(rs)
                rows.append({"fold_val_year": y, "model": n, "n_seed": len(rs), "mae_mean": m, "mae_std": ms,
                             "rmse_mean": r, "rmse_std": rsd})
    ro = pd.DataFrame(rows)
    ro.to_csv(os.path.join(out, "runs", "rolling_origin.csv"), index=False)
    print(ro.round(1).to_string(index=False))
    write_weights_txt(os.path.join(out, "weights.txt"), list(registry.values()))

    # ---------------------------------------------------------------- 6. TEST (dibuka satu kali)
    print("\n[6/6] Evaluasi Test 2018 (dibuka satu kali)")
    lock = TestLock(os.path.join(out, "runs", "TEST_LOCK.json"))
    st = lock.state()
    if st and st["status"] == "done" and not a.allow_reopen_test:
        print(f"  Test set sudah dibuka pada {st['waktu_buka']}. Hasil: runs/test_results.csv. "
              f"(Pembukaan ulang: --allow_reopen_test; akan dicatat.)")
        return
    if st and not a.allow_reopen_test:
        sys.exit("Percobaan pembukaan Test sebelumnya tidak selesai. Gunakan --allow_reopen_test (dicatat).")
    lock.start()
    if st:
        log_row(P["log"], stage="test", run_id="TEST_REOPENED", split="test", status="reopened",
                note=f"pembukaan ke-{lock.state()['n_dibuka']}")

    def load(n, entry=None):
        m = build_model(n, L, H).to(device)
        if entry:
            assert sha256_file(entry["path"]) == entry["sha256"], f"Hash bobot berubah: {entry['path']}"
            m.load_state_dict(torch.load(entry["path"], map_location=device))
        return m.eval()

    models = {"snaive24": [load("snaive24")], "snaive168": [load("snaive168")]}
    for n in names:
        models[n] = [load(n, registry[r["tag"]]) for r in final[n]]
    fdt = FoldData(df, TRAIN_END, L, H, device)  # df penuh (termasuk 2018); scaler tetap dari Train
    assert np.allclose(fdt.scaler.mean_, fd.scaler.mean_) and np.allclose(fdt.scaler.scale_, fd.scaler.scale_)
    chk, _ = leakage_checks(fdt, fdt.windows(fdt.times[0], TRAIN_END, cfg["train_stride"]),
                            fdt.windows(VAL_END, df.index[-1] + pd.Timedelta("1h"), 1), "test", VAL_END, df, train_hash)
    json.dump(chk, open(os.path.join(out, "runs", "leakage_audit_test.json"), "w"), indent=2)
    print(f"  Audit Train vs Test: {'LULUS' if chk['lulus'] else 'GAGAL'}")
    hi = df.index[-1] + pd.Timedelta("1h")
    res, errs = evaluate_group(fdt, VAL_END, hi, models, "dlinear", a.n_boot, a.block_days)
    res.to_csv(os.path.join(out, "runs", "test_results.csv"), index=False)
    for n, lst in errs.items():
        for i, e in enumerate(lst):
            mae, rmse = point_metrics(e)
            tag = final[n][i]["tag"] if n in final else n
            log_row(P["log"], stage="test", run_id=tag, model=n, fold_val_year=2017,
                    seed=final[n][i]["seed"] if n in final else 0, split="test", status="ok",
                    mae=round(mae, 2), rmse=round(rmse, 2), config_hash=cfg_hash(cfg))
    pd.set_option("display.width", 220)
    print(f"  Test 2018 (Jan - {df.index[-1].date()}), {int(res['n_hari'][0])} hari, CI 95% bootstrap blok {a.block_days} hari")
    print(res.round(3).to_string(index=False))

    ext = a.external_path
    if os.path.exists(ext):
        print(f"\n  Uji lintas-wilayah tanpa latih ulang: {ext}")
        dfe, repe = load_clean(ext)
        fde = FoldData(dfe, TRAIN_END, L, H, device)  # normalisasi memakai statistik Train wilayah itu sendiri
        rese, _ = evaluate_group(fde, VAL_END, dfe.index[-1] + pd.Timedelta("1h"), models, "dlinear", a.n_boot, a.block_days)
        rese.to_csv(os.path.join(out, "runs", "external_results.csv"), index=False)
        json.dump(repe, open(os.path.join(out, "runs", "external_data_report.json"), "w"), indent=2)
        print(rese.round(3).to_string(index=False))
    else:
        print(f"\n  (Berkas eksternal {ext} tidak ada; uji lintas-wilayah dilewati.)")
    lock.finish()
    write_weights_txt(os.path.join(out, "weights.txt"), list(registry.values()))
    print(f"\nSelesai dalam {(time.time() - t0) / 60:.1f} menit. Keluaran: {out}/runs, {out}/weights, {out}/weights.txt")


if __name__ == "__main__":
    main()
