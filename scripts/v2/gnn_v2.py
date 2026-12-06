"""
Experiment: a spatio-temporal graph neural network on the road graph against XGBoost, on the same
test rows. Not used by the map; results go to data/v2/gnn/report.json.

Model (small STGCN-like, all units in one pass per time step):
  * per unit: last 6 slots (3 h) of scores + "observed" mask -> GRU -> 64
  * + typical score at each target slot, calendar of the target, road attributes
  * 2 graph layers, each mixing the unit with the mean of its neighbours, its DOWNstream units
    (where its traffic goes) and its UPstream units: h' = h + relu(LN(W_s h + W_a A h + W_d D h + W_u U h))
  * head: change vs naive for 30 / 60 / 90 / 120 min at once; loss = L1 (MAE), like XGBoost
Split exactly like train_v2: test = last 20% of slots by target time, validation = tail of train;
active units from the train period only. The production XGBoost (models_v2, trained on data
before this test period) is scored on the same rows.

    PG_HOST=127.0.0.1 gnn-venv/bin/python scripts/v2/gnn_v2.py --days 28 [--gpu-gb 6]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from common import ROOT
from db import connect
from features_v2 import (FREE, GOOD_SLOT_SHARE, HIGHWAY_CODE, _directed, _slot_hist, build_rows, load_matrix,
                         model_score, naive_forecast)

HORIZONS = [1, 2, 3, 4]
WIN = 6
OUT = ROOT / "data" / "v2" / "gnn"


def sparse_norm(m, device):
    """Row-normalised (mean over neighbours) torch sparse matrix."""
    m = m.tocsr().astype(np.float32)
    deg = np.asarray(m.sum(1)).ravel()
    deg[deg == 0] = 1
    m = m.multiply(1 / deg[:, None]).tocoo()
    i = torch.tensor(np.vstack([m.row, m.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(i, torch.tensor(m.data), m.shape).coalesce().to(device)


class STGNN(nn.Module):
    def __init__(self, n_static, n_ctx, hid=64, layers=2):
        super().__init__()
        self.gru = nn.GRU(2, 32, batch_first=True)
        self.inp = nn.Linear(32 + n_static + n_ctx, hid)
        self.ws = nn.ModuleList(nn.Linear(hid, hid) for _ in range(layers))
        self.wa = nn.ModuleList(nn.Linear(hid, hid, bias=False) for _ in range(layers))
        self.wd = nn.ModuleList(nn.Linear(hid, hid, bias=False) for _ in range(layers))
        self.wu = nn.ModuleList(nn.Linear(hid, hid, bias=False) for _ in range(layers))
        self.ln = nn.ModuleList(nn.LayerNorm(hid) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, len(HORIZONS)))

    def forward(self, seq, static, ctx, A, D, U):
        _, h = self.gru(seq)                               # seq [N, WIN, 2]
        h = torch.relu(self.inp(torch.cat([h[0], static, ctx], 1)))
        for ws, wa, wd, wu, ln in zip(self.ws, self.wa, self.wd, self.wu, self.ln):
            h = h + torch.relu(ln(ws(h) + wa(torch.sparse.mm(A, h)) + wd(torch.sparse.mm(D, h)) + wu(torch.sparse.mm(U, h))))
        return self.head(h)                                # change vs naive per horizon [N, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=28)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--gpu-gb", type=float, default=6.0, help="cap on GPU memory (the GPU is shared)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--load", action="store_true", help="skip training, evaluate the saved data/v2/gnn/stgnn.pt")
    ap.add_argument("--with-xgb", action="store_true",
                    help="train XGBoost on the SAME panel and split (train_v2.run) and score GNN, XGBoost and their "
                         "average on identical test rows (the production models may have seen the test period)")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    if dev.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb / total))
    torch.set_num_threads(16)
    torch.manual_seed(0)
    np.random.seed(0)

    with connect() as conn:
        lo, hi = conn.execute("SELECT min(ts), max(ts) FROM traffic_obs").fetchone()
        p = load_matrix(conn, max(lo, hi - timedelta(days=a.days)), hi, min_ok_share=GOOD_SLOT_SHARE)
    S, T, N = p.S, p.S.shape[1], p.S.shape[0]
    split = int(T * 0.8)
    tr = S[:, :split]
    n_obs = (~np.isnan(tr)).sum(1)
    with np.errstate(invalid="ignore"):
        free = np.nansum(tr < 2.5, 1) / np.maximum(n_obs, 1)
    active = (n_obs >= 10) & (free < 0.99)
    hm, _ = _slot_hist(S, p.slots)
    typical = np.where(np.isnan(hm), FREE, hm).astype(np.float32)
    print(f"{N:,} units ({active.sum():,} active), {T} slots, test from {p.slots[split]} — device {dev}", flush=True)

    # static attributes
    u = p.units
    hw = np.zeros((N, len(HIGHWAY_CODE) + 2), np.float32)
    hw[np.arange(N), np.clip(u["highway"].values.astype(int), 0, hw.shape[1] - 1)] = 1
    dirs = np.stack([(u["dir"].values == k) for k in (-1, 0, 1)], 1).astype(np.float32)
    static = np.hstack([hw, dirs, u[["oneway"]].fillna(0).values.astype(np.float32),
                        np.nan_to_num(u[["lanes"]].values.astype(np.float32)) / 4,
                        np.log1p(u[["length_m"]].fillna(50).values.astype(np.float32)) / 5,
                        active[:, None].astype(np.float32)])
    down, up = _directed(u)
    A_, D_, U_ = (sparse_norm(m, dev) for m in (p.adj, down, up))
    static_t = torch.tensor(static, device=dev)
    act_t = torch.tensor(active, device=dev)
    slots_local = p.slots + pd.Timedelta(hours=5)
    hour = np.asarray(slots_local.hour + slots_local.minute / 60)
    wkend = np.asarray(slots_local.day_of_week >= 5).astype(np.float32)

    def tensors(t):
        """Inputs and targets for origin slot t (all units)."""
        idx = np.arange(t - WIN + 1, t + 1)
        W = S[:, idx]
        m = ~np.isnan(W)
        filled = np.where(m, W, typical[:, idx]) / 9.5
        seq = np.stack([filled, m.astype(np.float32)], 2)
        cur = S[:, t]
        tg = [min(t + h, T - 1) for h in HORIZONS]
        naive = np.stack([np.where(np.isnan(cur), typical[:, j], cur) for j in tg], 1).astype(np.float32)
        ctx_rows = [typical[:, j] / 9.5 for j in tg]
        ctx_glob = np.concatenate([[np.sin(2 * np.pi * hour[j] / 24), np.cos(2 * np.pi * hour[j] / 24), wkend[j]] for j in tg])
        ctx = np.hstack([np.stack(ctx_rows, 1), np.broadcast_to(ctx_glob, (N, len(ctx_glob))),
                         naive / 9.5]).astype(np.float32)
        y = np.stack([S[:, t + h] if t + h < T else np.full(N, np.nan, np.float32) for h in HORIZONS], 1)
        f = lambda x: torch.tensor(np.ascontiguousarray(x), device=dev)
        return f(seq.astype(np.float32)), f(ctx), f(naive), f(np.nan_to_num(y, nan=0.0)), f(~np.isnan(y))

    model = STGNN(static.shape[1], 4 + 12 + 4).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    origins_tr = np.arange(WIN, split - max(HORIZONS))
    cut = int(len(origins_tr) * 0.85)
    fit_o, val_o = origins_tr[:cut], origins_tr[cut:]
    test_o = np.arange(split - max(HORIZONS), T - 1)

    def run_epoch(origins, train):
        model.train(train)
        tot, cnt = torch.zeros(len(HORIZONS), device=dev), torch.zeros(len(HORIZONS), device=dev)
        for t in (np.random.permutation(origins) if train else origins):
            seq, ctx, naive, y, ym = tensors(int(t))
            with torch.set_grad_enabled(train):
                pred = torch.clamp(naive + model(seq, static_t, ctx, A_, D_, U_), FREE, 9.5)
                w = (ym & act_t[:, None]).float()
                # test / validation rows are defined by TARGET time inside the evaluated period
                err = (pred - y).abs() * w
                if train:
                    loss = err.sum() / w.sum().clamp(min=1)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            tot += err.sum(0).detach()
            cnt += w.sum(0)
        return (tot / cnt.clamp(min=1)).cpu().numpy()

    best, best_state, bad = 1e9, None, 0
    OUT.mkdir(parents=True, exist_ok=True)
    if a.load:
        best_state = torch.load(OUT / "stgnn.pt", map_location=dev)
    for ep in range(0 if a.load else a.epochs):
        te = time.time()
        tr_mae = run_epoch(fit_o, True)
        va_mae = run_epoch(val_o, False)
        print(f"epoch {ep}: train MAE {np.round(tr_mae, 4)} val MAE {np.round(va_mae, 4)} ({time.time() - te:.0f}s)", flush=True)
        if va_mae.mean() < best - 1e-4:
            best, bad = va_mae.mean(), 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, OUT / "stgnn.pt")          # keep the best epoch even if evaluation fails
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)

    # ---- test: the same rows as train_v2 (active units, target in the test period, target observed)
    model.eval()
    res = {}
    preds = {h: [] for h in HORIZONS}
    with torch.no_grad():
        for t in test_o:
            seq, ctx, naive, y, ym = tensors(int(t))
            pred = torch.clamp(naive + model(seq, static_t, ctx, A_, D_, U_), FREE, 9.5).cpu().numpy()
            for k, h in enumerate(HORIZONS):
                if split <= t + h < T:
                    preds[h].append(pd.DataFrame({"unit": np.arange(N), "t": t, "gnn": pred[:, k]}))
    import tempfile
    import xgboost as xgb
    models_dir = ROOT / "models_v2"
    tmp = None
    if a.with_xgb:                                   # same panel, same split: no leakage, fair comparison
        import train_v2
        tmp = tempfile.TemporaryDirectory()
        train_v2.run(p, HORIZONS, out=Path(tmp.name))
        models_dir = Path(tmp.name)
    meta = json.load(open(models_dir / "meta.json"))
    for h in HORIZONS:
        g = pd.concat(preds[h], ignore_index=True)
        te_o = np.arange(max(WIN, split - h), T - h)
        rows = build_rows(p, h, te_o, hist=(hm, _slot_hist(S, p.slots)[1]), unit_mask=active)
        rows = rows.merge(g, on=["unit", "t"], how="inner")
        y = rows["y"].values
        cong = y >= 5.5
        r = {"rows": int(len(rows)), "naive": float(np.mean(np.abs(naive_forecast(rows) - y))),
             "gnn": float(np.mean(np.abs(rows["gnn"].values - y)))}
        f = models_dir / f"xgb_reg_h{h}.json"
        if f.exists():
            reg = xgb.XGBRegressor()
            reg.load_model(f)
            target = reg.get_booster().attr("target") or meta.get("target", "absolute")
            px = model_score(reg, rows, meta["features"], target)
            key = "xgboost_same_split" if a.with_xgb else "xgboost_production"
            r[key] = float(np.mean(np.abs(px - y)))
            ens = (px + rows["gnn"].values) / 2
            r["ensemble_mean"] = float(np.mean(np.abs(ens - y)))
            for name, sc in (("gnn", rows["gnn"].values), ("xgboost", px), ("ensemble", ens)):
                r[f"jam_f1_{name}"] = float(f1_score(cong, sc >= 5.5))
        r["on_congested"] = {"gnn": float(np.mean(np.abs(rows["gnn"].values[cong] - y[cong]))),
                             "naive": float(np.mean(np.abs(naive_forecast(rows)[cong] - y[cong])))}
        res[str(h)] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
        res[str(h)]["jam_f1_naive"] = round(float(f1_score(cong, naive_forecast(rows) >= 5.5)), 4)
        print(f"TEST h={h}: {res[str(h)]}", flush=True)
    json.dump({"device": str(dev), "units": int(N), "active": int(active.sum()), "slots": int(T),
               "test_from": str(p.slots[split]), "best_val_mae": round(float(best), 4),
               "minutes": round((time.time() - t0) / 60, 1), "test": res},
              open(OUT / "report.json", "w"), indent=2)
    print(f"saved {OUT / 'report.json'} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
