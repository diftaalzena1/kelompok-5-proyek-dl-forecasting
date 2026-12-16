"""src/data.py - pemuatan, pembersihan, split berbasis waktu, windowing, dan audit kebocoran."""
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

TRAIN_END = pd.Timestamp("2017-01-01")  # eksklusif -> Train: 2002-2016
VAL_END = pd.Timestamp("2018-01-01")    # eksklusif -> Val: 2017, Test: 2018


def load_clean(path, max_gap=None):
    """Baca CSV (kolom 1 = waktu, kolom 2 = beban MW). Return (DataFrame[y, imputed], laporan)."""
    raw = pd.read_csv(path)
    tcol, vcol = raw.columns[0], raw.columns[1]
    raw[tcol] = pd.to_datetime(raw[tcol], errors="coerce")
    raw[vcol] = pd.to_numeric(raw[vcol], errors="coerce")
    n_raw = len(raw)
    raw = raw.dropna(subset=[tcol, vcol])
    rep = {
        "file": str(path),
        "n_baris_mentah": n_raw,
        "n_baris_nan_dibuang": n_raw - len(raw),
        "n_pelanggaran_urutan_waktu": int((raw[tcol].diff() < pd.Timedelta(0)).sum()),
        "n_timestamp_duplikat": int(raw[tcol].duplicated().sum()),
    }
    # duplikat timestamp (jam DST ganda) dirata-rata, lalu diurutkan menurut waktu
    s = raw.groupby(tcol)[vcol].mean().sort_index()
    full = pd.date_range(s.index.min(), s.index.max(), freq="h")
    s = s.reindex(full)
    imputed = s.isna().to_numpy()
    pad = np.diff(np.r_[0, imputed.astype(np.int8), 0])
    gaps = np.flatnonzero(pad == -1) - np.flatnonzero(pad == 1)
    longest = int(gaps.max()) if len(gaps) else 0
    if max_gap is not None and longest > max_gap:
        raise ValueError(f"Celah data {longest} jam melebihi batas {max_gap} jam")
    s = s.interpolate(method="time", limit_direction="both")  # hanya untuk jam yang hilang
    df = pd.DataFrame({"y": s.to_numpy(dtype=np.float64), "imputed": imputed}, index=full)
    df.index.name = "waktu"
    rep.update({"n_jam_hilang_diimputasi": int(imputed.sum()), "celah_terpanjang_jam": longest,
                "waktu_awal": str(df.index[0]), "waktu_akhir": str(df.index[-1]), "n_jam_bersih": len(df)})
    return df, rep


def calendar_features(index):
    """sin/cos jam-dalam-hari dan hari-dalam-minggu (diketahui sebelumnya, bukan kebocoran)."""
    h = index.hour.to_numpy() + index.minute.to_numpy() / 60.0
    d = index.dayofweek.to_numpy() + h / 24.0
    f = [np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
         np.sin(2 * np.pi * d / 7), np.cos(2 * np.pi * d / 7)]
    return np.stack(f, 1).astype(np.float32)


class Windows:
    """Kumpulan window (riwayat L jam -> target H jam) yang diambil on-the-fly dari deret di device."""

    def __init__(self, fd, origins):
        self.fd, self.origins = fd, origins  # origins: indeks jam target pertama
        self.offs = torch.arange(-fd.L, fd.H, device=fd.device)

    def __len__(self):
        return len(self.origins)

    def batch(self, ids):
        base = self.origins[ids][:, None] + self.offs[None, :]  # (B, L+H)
        s = self.fd.series[base]
        return s[:, :self.fd.L], self.fd.cal[base], s[:, self.fd.L:]

    def target_valid(self):
        """(N,H) True bila jam target adalah pengukuran asli (bukan hasil imputasi)."""
        base = self.origins[:, None] + torch.arange(0, self.fd.H, device=self.fd.device)[None, :]
        return ~self.fd.imputed_t[base].cpu().numpy()


class FoldData:
    """Satu 'lipatan': scaler di-fit HANYA pada data sebelum train_end."""

    def __init__(self, df, train_end, L, H, device):
        self.L, self.H, self.device = L, H, device
        self.times, self.train_end = df.index, pd.Timestamp(train_end)
        tr = df.loc[df.index < self.train_end, "y"].to_numpy().reshape(-1, 1)
        self.scaler = StandardScaler().fit(tr)
        z = self.scaler.transform(df["y"].to_numpy().reshape(-1, 1)).ravel().astype(np.float32)
        self.series = torch.tensor(z, device=device)
        self.cal = torch.tensor(calendar_features(df.index), device=device)
        self.imputed_t = torch.tensor(df["imputed"].to_numpy(), device=device)

    def to_mw(self, z):
        return z * self.scaler.scale_[0] + self.scaler.mean_[0]

    def windows(self, lo, hi, stride=1, midnight=False):
        """Window yang JAM TARGET-nya di [lo, hi). Input boleh mundur ke masa lalu (riwayat sah).
        midnight=True: origin selalu pukul 00:00 (satu prakiraan per hari)."""
        i0 = max(int(self.times.searchsorted(pd.Timestamp(lo))), self.L)
        i1 = int(self.times.searchsorted(pd.Timestamp(hi)))
        if midnight:
            while i0 < i1 and self.times[i0].hour != 0:
                i0 += 1
        origins = np.arange(i0, i1 - self.H + 1, stride)
        return Windows(self, torch.tensor(origins, device=self.device, dtype=torch.long))


def hash_windows(w, bs=8192):
    """Himpunan hash vektor target (MW dibulatkan) tiap window, untuk deteksi duplikat antar-split."""
    out = set()
    for i in range(0, len(w), bs):
        ids = torch.arange(i, min(i + bs, len(w)), device=w.fd.device)
        y = np.round(w.fd.to_mw(w.batch(ids)[2].cpu().numpy())).astype(np.int32)
        out.update(hash(r.tobytes()) for r in y)
    return out


def leakage_checks(fd, train_w, other_w, nama, other_start, df, train_hashes=None):
    """Audit kebocoran Train vs split lain. Return (hasil, hash_train)."""
    t, H = fd.times, fd.H
    last_train = t[int(train_w.origins[-1]) + H - 1]
    first_other = t[int(other_w.origins[0])]
    n_tr = int((t < fd.train_end).sum())
    one = pd.Timedelta("1h")
    dekat = any(bool(df.loc[b - one: b + one, "imputed"].any()) for b in (fd.train_end, pd.Timestamp(other_start)))
    th = train_hashes if train_hashes is not None else hash_windows(train_w)
    n_dup = len(th & hash_windows(other_w))
    ok_scaler = bool(fd.scaler.n_samples_seen_ == n_tr and
                     np.isclose(fd.scaler.mean_[0], df.loc[df.index < fd.train_end, "y"].mean()))
    rincian = {
        f"target_train_terakhir": str(last_train), f"target_{nama}_pertama": str(first_other),
        "target_terpisah_waktu": bool(last_train < first_other),
        "scaler_hanya_dari_train": ok_scaler, "jam_scaler_fit": n_tr,
        "imputasi_di_batas_split": dekat,
        f"window_target_identik_train_vs_{nama}": n_dup,
    }
    lulus = rincian["target_terpisah_waktu"] and ok_scaler and not dekat and n_dup == 0
    return {"lulus": bool(lulus), "rincian": rincian}, th
