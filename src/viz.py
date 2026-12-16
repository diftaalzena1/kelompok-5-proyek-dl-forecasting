"""src/viz.py - figur siap tempel untuk laporan.
Hanya memakai hasil yang sudah tersimpan (runs/*.csv, weights/) dan data Train/Val.
Test TIDAK dievaluasi ulang: contoh prakiraan dan analisis galat memakai Val 2017."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data import TRAIN_END, VAL_END, FoldData, load_clean
from evaluate import predict
from models import build_model

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "figure.dpi": 100, "savefig.dpi": 300})
KOL = False  # True: ukuran selebar satu kolom IEEE (3,4 inci)
ABU, JNG, BIRU, MUDA = "#7f7f7f", "#E69F00", "#0072B2", "#56B4E9"


def label_warna(main):
    nm = {"cnn": "1D-CNN", "gru": "GRU"}[main]
    lab = {"snaive24": "Seasonal Naive-24", "snaive168": "Seasonal Naive-168", "dlinear": "DLinear",
           main: nm, main + "_nocal": nm + " tanpa kalender"}
    col = {"snaive24": ABU, "snaive168": "#bdbdbd", "dlinear": JNG, main: BIRU, main + "_nocal": MUDA}
    return lab, col


def simpan(fig, d, nama, ket, kets):
    fig.savefig(os.path.join(d, nama + ".png"), bbox_inches="tight")
    plt.close(fig)
    kets.append(f"{nama}.png\n{ket}\n")
    print("  dibuat:", nama + ".png")


def fig_split(df, d, kets):
    h = df["y"].resample("D").mean() / 1000
    fig, ax = plt.subplots(figsize=(3.4, 2.3) if KOL else (7.1, 2.4))
    for lo, hi, c, lab in [(h.index[0], TRAIN_END, BIRU, "Train 2002-2016"), (TRAIN_END, VAL_END, JNG, "Val 2017"),
                           (VAL_END, h.index[-1] + pd.Timedelta("1D"), "#D55E00", "Test 1 Jan-3 Agu 2018")]:
        s = h[(h.index >= lo) & (h.index < hi)]
        ax.plot(s.index, s.values, color=c, lw=0.5, label=lab)
    ax.set_ylabel("Beban harian (GW)" if KOL else "Beban rata-rata harian (GW)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=5.5 if KOL else 7)
    simpan(fig, d, "fig1_split_data", "Gambar 1. Beban PJME rata-rata harian dan pembagian Train, Val, dan Test berbasis waktu. "
           "Test hanya mencakup 1 Januari sampai 3 Agustus 2018.", kets)


def fig_rolling(runs, main, lab, col, d, kets):
    ro = pd.read_csv(os.path.join(runs, "rolling_origin.csv"))
    mods = ["snaive24", "dlinear", main]
    folds = sorted(ro["fold_val_year"].unique())
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    w = 0.26
    for i, m in enumerate(mods):
        s = ro[ro["model"] == m].set_index("fold_val_year").loc[folds]
        ax.bar(np.arange(len(folds)) + (i - 1) * w, s["mae_mean"], w, yerr=s["mae_std"], capsize=2,
               color=col[m], label=lab[m])
    ax.set_xticks(range(len(folds)))
    ax.set_xticklabels([f"Val {f}" for f in folds])
    ax.set_ylabel("MAE (MW)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=6, columnspacing=0.8, handlelength=1.2)
    simpan(fig, d, "fig2_rolling_origin", "Gambar 3. MAE pada tiga lipatan rolling-origin (rata-rata tiga seed, batang galat = simpangan baku antar-seed).", kets)


def fig_test(runs, main, lab, col, d, kets):
    t = pd.read_csv(os.path.join(runs, "test_results.csv")).set_index("model")
    order = ["snaive168", "snaive24", "dlinear", main + "_nocal", main]
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.4)) if KOL else plt.subplots(1, 2, figsize=(7.1, 2.3), sharey=True)
    for ax, k, ttl in zip(axs, ("mae", "rmse"), ("MAE (MW)", "RMSE (MW)")):
        for i, m in enumerate(order):
            r = t.loc[m]
            ax.errorbar(r[f"{k}_mean"], i, xerr=[[r[f"{k}_mean"] - r[f"{k}_ci_low"]], [r[f"{k}_ci_high"] - r[f"{k}_mean"]]],
                        fmt="o", color=col[m], capsize=3)
            ax.text(r[f"{k}_ci_high"] * 1.01, i, f"{r[f'{k}_mean']:,.0f}".replace(",", "."), va="center", fontsize=7)
        ax.set_xlabel(ttl)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([lab[m].replace(" tanpa", "\ntanpa") if KOL else lab[m] for m in order])
    simpan(fig, d, "fig3_test_ci", "Gambar 4. MAE dan RMSE pada Test 2018 dengan selang kepercayaan 95% (bootstrap blok 7 hari, rata-rata tiga seed).", kets)


def fig_selisih(runs, main, d, kets):
    rows = []
    for berkas, nama in (("test_results.csv", "PJME (Test)"), ("external_results.csv", "PJMW (lintas-wilayah)")):
        p = os.path.join(runs, berkas)
        if os.path.exists(p):
            t = pd.read_csv(p).set_index("model")
            for m, ln, c in ((main, "1D-CNN", BIRU), (main + "_nocal", "1D-CNN tanpa kalender", MUDA)):
                r = t.loc[m]
                rows.append((f"{nama}:\n{ln}" if KOL else f"{nama}: {ln}", r["d_mae_vs_dlinear"], r["d_mae_ci_low"], r["d_mae_ci_high"], c))
    fig, ax = plt.subplots(figsize=(3.4, 2.4) if KOL else (3.5, 2.3))
    for i, (n, mu, lo, hi, c) in enumerate(rows[::-1]):
        ax.errorbar(mu, i, xerr=[[mu - lo], [hi - mu]], fmt="o", color=c, capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=5.5 if KOL else 6.5)
    ax.set_xlabel("Selisih MAE vs DLinear (MW); < 0 = lebih baik" if KOL else "Selisih MAE terhadap DLinear (MW); < 0 = lebih baik")
    simpan(fig, d, "fig4_selisih_dlinear", "Gambar 5. Selisih MAE berpasangan terhadap DLinear beserta CI 95% (bootstrap blok). "
           "Selang yang tidak memuat nol berarti perbedaan konsisten pada data yang diuji.", kets)


def fig_alur(d, kets):
    """Diagram alur pipeline (tidak bergantung pada data)."""
    from matplotlib.patches import FancyBboxPatch
    langkah = [
        ("Data mentah PJME", "145.366 baris, urutan tidak kronologis", BIRU),
        ("Pembersihan", "urutkan, rata-rata duplikat, imputasi 30 jam", BIRU),
        ("Split berbasis waktu", "Train 2002-2016 | Val 2017 | Test 2018 (tidak dimuat)", BIRU),
        ("Scaler hanya dari Train + windowing", "168 jam riwayat -> 24 jam target", BIRU),
        ("Audit kebocoran otomatis", "waktu target, scaler, imputasi batas, window identik", BIRU),
        ("Baseline dan eksplorasi (Val, 1 seed)", "Seasonal Naive; CNN vs GRU -> pilih model utama", JNG),
        ("Model final, 3 seed (Val)", "DLinear, 1D-CNN, CNN tanpa kalender; rolling-origin", JNG),
        ("Test 2018 dibuka satu kali (dikunci)", "MAE, RMSE, CI bootstrap blok; uji lintas-wilayah PJMW", "#D55E00"),
    ]
    n = len(langkah)
    fig, ax = plt.subplots(figsize=(3.4, 4.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, n); ax.axis("off"); ax.grid(False)
    for i, (jdl, ket, c) in enumerate(langkah):
        y = n - 1 - i
        ax.add_patch(FancyBboxPatch((0.03, y + 0.26), 0.94, 0.58, boxstyle="round,pad=0.0,rounding_size=0.06",
                                    fc="white", ec=c, lw=1.4))
        ax.text(0.07, y + 0.66, jdl, fontsize=6.3, fontweight="bold", va="center")
        ax.text(0.07, y + 0.42, ket, fontsize=5.2, va="center", color="#333333")
        if i < n - 1:
            ax.annotate("", xy=(0.5, y - 0.14), xytext=(0.5, y + 0.26),
                        arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#555555", mutation_scale=7, shrinkA=0, shrinkB=0))
    simpan(fig, d, "fig1b_alur_pipeline", "Gambar 2. Alur pipeline: biru = data pengembangan (Train), jingga = Val, merah = Test. Test baru dibuka pada tahap terakhir.", kets)


def muat(name, seed, wdir, L, H):
    m = build_model(name, L, H)
    p = os.path.join(wdir, f"{name}_f2017_s{seed}.pt")
    if os.path.exists(p):
        m.load_state_dict(torch.load(p, map_location="cpu"))
    return m.eval()


def fig_contoh(fd, main, seed, wdir, lab, col, d, kets):
    mods = {n: muat(n, seed, wdir, fd.L, fd.H) for n in ("snaive24", "dlinear", main)}
    mingg = [("2017-01-16", "Minggu 16-22 Januari 2017"), ("2017-07-17", "Minggu 17-23 Juli 2017")]
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 4.6) if KOL else (7.1, 4.4))
    fig.subplots_adjust(hspace=0.55 if KOL else 0.5)
    for ax, (awal, jdl) in zip(axs, mingg):
        lo = pd.Timestamp(awal)
        w = fd.windows(lo, lo + pd.Timedelta("7D"), stride=24, midnight=True)
        waktu = pd.date_range(lo, periods=168, freq="h")
        y = fd.to_mw(predict(mods["dlinear"], w)[1]).ravel()
        ax.plot(waktu, y / 1000, color="k", lw=1.2, label="Aktual")
        for n, m in mods.items():
            ax.plot(waktu, fd.to_mw(predict(m, w)[0]).ravel() / 1000, color=col[n], lw=0.9, label=lab[n])
        ax.set_title(jdl, loc="left")
        ax.set_ylabel("Beban (GW)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    if KOL:
        axs[0].legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.13), fontsize=5, columnspacing=0.8, handlelength=1.2)
    else:
        axs[0].legend(ncol=4, frameon=False, loc="upper right", fontsize=7)
    simpan(fig, d, "fig5_contoh_prakiraan", "Gambar 6. Contoh prakiraan 24 jam (origin harian pukul 00.00) pada Val 2017, seed 42. "
           "Dua minggu ditetapkan sebelum melihat hasil (satu musim dingin, satu musim panas); bukan data Test.", kets)


def fig_galat(fd, main, seeds, wdir, lab, col, d, kets):
    w = fd.windows(TRAIN_END, VAL_END, stride=24, midnight=True)
    valid = w.target_valid()
    dow = fd.times[w.origins.cpu().numpy()].dayofweek.to_numpy()
    res = {}
    for n in ("snaive24", "dlinear", main):
        mods = [muat(n, 0, wdir, fd.L, fd.H)] if n == "snaive24" else [muat(n, s, wdir, fd.L, fd.H) for s in seeds]
        per_jam, per_hari = [], []
        for m in mods:
            p, y = predict(m, w)
            e = np.abs(fd.to_mw(p) - fd.to_mw(y)) * valid
            per_jam.append(e.sum(0) / valid.sum(0))
            wk = dow < 5
            per_hari.append([e[wk].sum() / valid[wk].sum(), e[~wk].sum() / valid[~wk].sum()])
        res[n] = (np.mean(per_jam, 0), np.mean(per_hari, 0))
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 4.0), gridspec_kw={"height_ratios": [1.4, 1]}) if KOL else plt.subplots(1, 2, figsize=(7.1, 2.4), gridspec_kw={"width_ratios": [2, 1]})
    for n, (jam, _) in res.items():
        axs[0].plot(range(24), jam, color=col[n], marker="o", ms=2.5, lw=1, label=lab[n])
    axs[0].set_xlabel("Jam dalam sehari (target)")
    axs[0].set_ylabel("MAE (MW)")
    axs[0].set_xticks(range(0, 24, 3))
    axs[0].legend(frameon=False)
    for i, (n, (_, hr)) in enumerate(res.items()):
        axs[1].bar(np.arange(2) + (i - 1) * 0.26, hr, 0.26, color=col[n], label=lab[n])
    axs[1].set_xticks([0, 1])
    axs[1].set_xticklabels(["Hari kerja", "Akhir pekan"])
    axs[1].set_ylabel("MAE (MW)")
    axs[1].set_ylim(0, axs[1].get_ylim()[1] * 1.3)
    if not KOL:
        axs[1].legend(frameon=False, fontsize=6, loc="upper center")
    else:
        fig.subplots_adjust(hspace=0.55)
    simpan(fig, d, "fig6_galat_jam_hari", "Gambar 7. MAE pada Val 2017 menurut jam dalam sehari dan jenis hari (rata-rata tiga seed untuk model berparameter). "
           "Analisis ini memakai Val, bukan Test.", kets)


def fig_bobot(wdir, seeds, d, kets):
    W = [torch.load(os.path.join(wdir, f"dlinear_f2017_s{s}.pt"), map_location="cpu") for s in seeds]
    tren = np.mean([w["lin_trend.weight"].numpy() for w in W], 0)  # (24, 168)
    musim = np.mean([w["lin_seas.weight"].numpy() for w in W], 0)
    x = np.arange(168) - 168  # jam relatif terhadap origin (-1 = jam terakhir yang diketahui)
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.5) if KOL else (7.1, 3.2), sharex=True)
    for ax, mat, ttl in zip(axs, (tren, musim), ("Komponen tren", "Komponen musiman")):
        for h, c in ((0, BIRU), (11, JNG), (23, "#009E73")):
            ax.plot(x, mat[h], color=c, lw=0.8, label=f"h = {h}")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel("Bobot")
        ax.set_title(ttl, loc="left")
    axs[0].legend(frameon=False, ncol=3, loc="upper left", fontsize=6 if KOL else 7)
    axs[1].set_xlabel("Jam relatif terhadap origin (-1 = jam terakhir yang diketahui)")
    simpan(fig, d, "fig7_bobot_dlinear", "Gambar 8. Bobot DLinear (rata-rata tiga seed) untuk jam prakiraan ke-h = 0, 11, dan 23: komponen tren (atas) dan musiman (bawah).", kets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--fig_dir", default="figures")
    ap.add_argument("--kolom", action="store_true", help="figur selebar satu kolom IEEE (3,4 inci)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    a = ap.parse_args()
    global KOL
    KOL = a.kolom
    if KOL:
        plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5, "legend.fontsize": 5.5, "xtick.labelsize": 6, "ytick.labelsize": 6})
        if a.fig_dir == "figures":
            a.fig_dir = "figures_kolom"
    runs, wdir = os.path.join(a.out_dir, "runs"), os.path.join(a.out_dir, "weights")
    fdir = os.path.join(a.out_dir, a.fig_dir)
    os.makedirs(fdir, exist_ok=True)
    main_name = json.load(open(os.path.join(runs, "model_selection.json")))["dipilih"]
    lab, col = label_warna(main_name)
    df, _ = load_clean(a.data_path, max_gap=3)
    fd = FoldData(df[df.index < VAL_END], TRAIN_END, 168, 24, "cpu")  # Test tidak dimuat
    kets = []
    print(f"Membuat figur di {fdir} (model utama: {main_name})")
    fig_split(df, fdir, kets)
    fig_alur(fdir, kets)
    fig_rolling(runs, main_name, lab, col, fdir, kets)
    fig_test(runs, main_name, lab, col, fdir, kets)
    fig_selisih(runs, main_name, fdir, kets)
    fig_contoh(fd, main_name, a.seeds[0], wdir, lab, col, fdir, kets)
    fig_galat(fd, main_name, a.seeds, wdir, lab, col, fdir, kets)
    fig_bobot(wdir, a.seeds, fdir, kets)
    open(os.path.join(fdir, "keterangan_gambar.txt"), "w", encoding="utf-8").write("\n".join(kets))
    print("Selesai. Keterangan gambar: keterangan_gambar.txt")


if __name__ == "__main__":
    main()
