"""src/models.py - Seasonal Naive, DLinear, dan model utama (1D-CNN / GRU ringan)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SeasonalNaive(nn.Module):
    """y_hat[t+h] = y[t+h-period]. Tanpa parameter dan deterministik."""

    def __init__(self, L, H, period=24):
        super().__init__()
        assert L >= period
        self.register_buffer("idx", (L - period) + (torch.arange(H) % period))

    def forward(self, x, c=None):
        return x[:, self.idx]


class DLinear(nn.Module):
    """DLinear (Zeng dkk., 2023): dekomposisi moving-average -> dua lapisan linear (tren + musiman)."""

    def __init__(self, L, H, kernel=25):
        super().__init__()
        self.k = kernel
        self.lin_trend, self.lin_seas = nn.Linear(L, H), nn.Linear(L, H)
        for lin in (self.lin_trend, self.lin_seas):
            nn.init.constant_(lin.weight, 1.0 / L)
            nn.init.zeros_(lin.bias)

    def forward(self, x, c=None):
        pad = (self.k - 1) // 2
        xp = torch.cat([x[:, :1].expand(-1, pad), x, x[:, -1:].expand(-1, pad)], 1)
        trend = F.avg_pool1d(xp.unsqueeze(1), self.k, stride=1).squeeze(1)
        return self.lin_trend(trend) + self.lin_seas(x - trend)


def _sequence(x, c, L, use_cal):
    s = x.unsqueeze(-1)
    return torch.cat([s, c[:, :L]], -1) if use_cal else s  # (B, L, C)


class CNN1D(nn.Module):
    """1D-CNN dilated ringan. Keluaran = Seasonal Naive-24 + koreksi hasil jaringan (residual)."""

    def __init__(self, L, H, use_cal=True, ch=48, hidden=128, drop=0.1):
        super().__init__()
        self.L, self.use_cal = L, use_cal
        layers, c_prev = [], 1 + (4 if use_cal else 0)
        for d in (1, 2, 4, 8):
            layers += [nn.Conv1d(c_prev, ch, 5, padding=2 * d, dilation=d), nn.GELU()]
            c_prev = ch
        self.conv = nn.Sequential(*layers)
        n_in = 2 * ch + (H * 4 if use_cal else 0)
        self.head = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, H))
        self.naive = SeasonalNaive(L, H, 24)

    def forward(self, x, c):
        h = self.conv(_sequence(x, c, self.L, self.use_cal).transpose(1, 2))
        z = torch.cat([h[:, :, -1], h.mean(-1)], 1)
        if self.use_cal:
            z = torch.cat([z, c[:, self.L:].reshape(len(x), -1)], 1)
        return self.naive(x) + self.head(z)


class GRUNet(nn.Module):
    """GRU 1 lapis ringan. Keluaran = Seasonal Naive-24 + koreksi hasil jaringan (residual)."""

    def __init__(self, L, H, use_cal=True, hid=64, hidden=128, drop=0.1):
        super().__init__()
        self.L, self.use_cal = L, use_cal
        self.rnn = nn.GRU(1 + (4 if use_cal else 0), hid, batch_first=True)
        n_in = hid + (H * 4 if use_cal else 0)
        self.head = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, H))
        self.naive = SeasonalNaive(L, H, 24)

    def forward(self, x, c):
        _, h = self.rnn(_sequence(x, c, self.L, self.use_cal))
        z = h[-1]
        if self.use_cal:
            z = torch.cat([z, c[:, self.L:].reshape(len(x), -1)], 1)
        return self.naive(x) + self.head(z)


def build_model(name, L, H):
    if name == "snaive24":
        return SeasonalNaive(L, H, 24)
    if name == "snaive168":
        return SeasonalNaive(L, H, 168)
    if name == "dlinear":
        return DLinear(L, H)
    base, use_cal = (name[:-6], False) if name.endswith("_nocal") else (name, True)
    if base == "cnn":
        return CNN1D(L, H, use_cal)
    if base == "gru":
        return GRUNet(L, H, use_cal)
    raise ValueError(f"Model tidak dikenal: {name}")


def n_params(model):
    return sum(p.numel() for p in model.parameters())
