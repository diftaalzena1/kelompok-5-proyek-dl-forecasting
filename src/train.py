"""src/train.py - pelatihan (early stopping di Val), checkpoint, SHA-256 bobot, dan log run."""
import csv
import hashlib
import json
import os
import random
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn

from evaluate import metrics_on
from models import build_model, n_params

LOG_FIELDS = ["timestamp", "stage", "run_id", "model", "fold_val_year", "seed", "split", "status",
              "n_params", "epochs", "best_val_loss", "mae", "rmse", "train_seconds", "device",
              "torch", "config_hash", "weights_sha256", "note"]


def device_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def cfg_hash(cfg):
    """Hash hyperparameter + kode model/training; checkpoint lama tidak dipakai jika ini berubah."""
    here = os.path.dirname(os.path.abspath(__file__))
    blob = json.dumps({k: cfg[k] for k in ("lookback", "horizon", "epochs", "patience", "batch_size",
                                            "lr", "wd", "train_stride")}, sort_keys=True)
    for fn in ("models.py", "train.py", "data.py"):
        blob += open(os.path.join(here, fn), encoding="utf-8").read()
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def log_row(path, **kw):
    kw.setdefault("timestamp", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    kw.setdefault("device", device_name())
    kw.setdefault("torch", torch.__version__)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: kw.get(k, "") for k in LOG_FIELDS})


@torch.no_grad()
def val_loss(model, w, bs=2048):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(w), bs):
        ids = torch.arange(i, min(i + bs, len(w)), device=w.fd.device)
        x, c, y = w.batch(ids)
        tot += ((model(x, c) - y) ** 2).sum().item()
        n += y.numel()
    return tot / n


def fit(model, train_w, val_w, cfg, seed):
    """Huber loss + AdamW + ReduceLROnPlateau; early stopping & pemilihan epoch HANYA dari Val."""
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.HuberLoss(delta=1.0)
    g = torch.Generator().manual_seed(seed)
    best, bad, state, hist = float("inf"), 0, None, []
    for _ in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(train_w), generator=g).to(train_w.fd.device)
        for i in range(0, len(perm), cfg["batch_size"]):
            x, c, y = train_w.batch(perm[i:i + cfg["batch_size"]])
            opt.zero_grad(set_to_none=True)
            loss_fn(model(x, c), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = val_loss(model, val_w)
        sched.step(v)
        hist.append(v)
        if v < best - 1e-6:
            best, bad = v, 0
            state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(state)
    return {"best_val_loss": best, "epochs": len(hist)}


def run_model(name, seed, fold, fd, train_w, val_es, val_rep, cfg, P, stage):
    """Latih (atau muat ulang bila checkpoint + hash konfigurasi sama), evaluasi di Val, catat ke log.
    Gagal -> dicatat status=failed dan mengembalikan None."""
    tag = f"{name}_f{fold}_s{seed}"
    wpath = os.path.join(P["weights"], tag + ".pt")
    mpath = wpath[:-3] + ".json"
    chash = cfg_hash(cfg)
    rec = dict(stage=stage, run_id=tag, model=name, fold_val_year=fold, seed=seed, split="val", config_hash=chash)
    try:
        set_seed(seed)
        model = build_model(name, cfg["lookback"], cfg["horizon"]).to(fd.device)
        npar, trainable = n_params(model), n_params(model) > 0
        meta, status = {}, "ok"
        if trainable and cfg["resume"] and os.path.exists(wpath) and os.path.exists(mpath):
            m = json.load(open(mpath))
            if m.get("config_hash") == chash and m.get("sha256") == sha256_file(wpath):
                meta, status = m, "resumed"
                model.load_state_dict(torch.load(wpath, map_location=fd.device))
        if trainable and status != "resumed":
            t0 = time.time()
            info = fit(model, train_w, val_es, cfg, seed)
            torch.save(model.state_dict(), wpath)
            meta = {**info, "train_seconds": round(time.time() - t0, 1), "config_hash": chash,
                    "sha256": sha256_file(wpath)}
            json.dump(meta, open(mpath, "w"))
        mae, rmse = metrics_on(model, val_rep)
        log_row(P["log"], **rec, status=status, n_params=npar, epochs=meta.get("epochs", ""),
                best_val_loss=meta.get("best_val_loss", ""), mae=round(mae, 2), rmse=round(rmse, 2),
                train_seconds=meta.get("train_seconds", ""), weights_sha256=meta.get("sha256", ""))
        print(f"  [{stage}] {tag:<24} {status:<7} val MAE={mae:8.1f}  RMSE={rmse:8.1f}")
        return {"tag": tag, "name": name, "seed": seed, "fold": fold, "mae": mae, "rmse": rmse,
                "best_val_loss": meta.get("best_val_loss"), "path": wpath if trainable else None,
                "sha256": meta.get("sha256", "")}
    except Exception as e:  # run gagal tetap dicatat
        import traceback
        traceback.print_exc()
        log_row(P["log"], **rec, status="failed", note=f"{type(e).__name__}: {e}"[:300])
        print(f"  [{stage}] {tag:<24} GAGAL: {e}")
        return None


def write_weights_txt(path, runs):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Bobot model (state_dict PyTorch). Hash = SHA-256 dari berkas .pt\n")
        f.write("# path | sha256 | model | fold_val_year | seed | ukuran_byte\n")
        for r in sorted(runs, key=lambda r: r["tag"]):
            f.write(f"{os.path.relpath(r['path'], os.path.dirname(path) or '.')} | {r['sha256']} | "
                    f"{r['name']} | {r['fold']} | {r['seed']} | {os.path.getsize(r['path'])}\n")
