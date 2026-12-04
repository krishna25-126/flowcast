"""M8 LSTM from scratch in PyTorch — next-window traffic-volume prediction.

Why "from scratch": we implement the LSTM cell equations explicitly
(forget/input/output gates + cell-state update) rather than calling nn.LSTM.
This makes the math auditable and is the same discipline the stock report
applied when it re-implemented gradient descent (Section 4.1) before using
scikit-learn.

Task: predict next-window traffic_volume from a 60-window sequence of
[traffic_volume, avg_speed, occupancy]. 60 x 30 min = 30 h of context.
Target is target_traffic_volume (already created by Day 3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils import get_logger, load_config, resolve, set_seed

log = get_logger("dl_model")

SEQ_LEN = 60
CHANNELS = ["traffic_volume", "avg_speed", "occupancy"]
TARGET = "target_traffic_volume"


# --------------------------------------------------------------------------- #
# LSTM cell from scratch
# --------------------------------------------------------------------------- #
class LSTMCellFromScratch(nn.Module):
    """One LSTM timestep — implements the four gate equations explicitly.

    i_t = sigmoid(W_ii x_t + b_ii + W_hi h_{t-1} + b_hi)
    f_t = sigmoid(W_if x_t + b_if + W_hf h_{t-1} + b_hf)
    g_t = tanh   (W_ig x_t + b_ig + W_hg h_{t-1} + b_hg)
    o_t = sigmoid(W_io x_t + b_io + W_ho h_{t-1} + b_ho)
    c_t = f_t * c_{t-1} + i_t * g_t
    h_t = o_t * tanh(c_t)
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        # One Linear for input (x) and one for hidden (h); 4 * hidden outputs
        # = (i, f, g, o) concatenated.
        self.W_x = nn.Linear(input_size, 4 * hidden_size)
        self.W_h = nn.Linear(hidden_size, 4 * hidden_size)

    def forward(self, x_t, h_prev, c_prev):
        gates = self.W_x(x_t) + self.W_h(h_prev)          # (B, 4H)
        i, f, g, o = gates.chunk(4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return h, c


class LSTMModel(nn.Module):
    """Sequence model: stack of from-scratch LSTM cells + linear head."""

    def __init__(self, input_size: int = 3, hidden_size: int = 32, num_layers: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.cells = nn.ModuleList(
            [LSTMCellFromScratch(input_size if i == 0 else hidden_size, hidden_size)
             for i in range(num_layers)]
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):                                 # x: (B, T, C)
        B, T, _ = x.shape
        h = [torch.zeros(B, self.hidden_size, device=x.device) for _ in self.cells]
        c = [torch.zeros(B, self.hidden_size, device=x.device) for _ in self.cells]
        for t in range(T):
            inp = x[:, t, :]
            for layer, cell in enumerate(self.cells):
                h[layer], c[layer] = cell(inp, h[layer], c[layer])
                inp = h[layer]
        return self.head(h[-1]).squeeze(-1)               # (B,)


# --------------------------------------------------------------------------- #
# Data prep: build 60-window sequences per road
# --------------------------------------------------------------------------- #
def build_sequences(df: pd.DataFrame, seq_len: int = SEQ_LEN):
    """Return (X_seq, y) arrays for one split. X_seq: (N, seq_len, 3)."""
    df = df.sort_values(["road_id", "dt"]).reset_index(drop=True)
    # Standardise channels globally by train stats — fit on train ONLY in run().
    X_seq, y = [], []
    for road, g in df.groupby("road_id", sort=False):
        vals = g[CHANNELS].to_numpy(dtype=np.float32)
        targets = g[TARGET].to_numpy(dtype=np.float32)
        for i in range(seq_len, len(g)):
            if not np.isnan(targets[i]) and not np.isnan(vals[i - seq_len:i]).any():
                X_seq.append(vals[i - seq_len:i])
                y.append(targets[i])
    X_seq = np.stack(X_seq) if X_seq else np.zeros((0, seq_len, len(CHANNELS)), dtype=np.float32)
    y = np.array(y, dtype=np.float32) if y else np.zeros(0, dtype=np.float32)
    return X_seq, y


def standardise(X_tr, X_te, X_va):
    """Fit feature mean/std on train only, apply to val/test. Leakage-safe."""
    mean = X_tr.reshape(-1, X_tr.shape[-1]).mean(axis=0)
    std = X_tr.reshape(-1, X_tr.shape[-1]).std(axis=0)
    std[std == 0] = 1.0
    return ((X_tr - mean) / std, (X_va - mean) / std, (X_te - mean) / std)


def y_standardise(y_tr, y_va, y_te):
    m, s = float(y_tr.mean()), float(y_tr.std() or 1.0)
    return (y_tr - m) / s, (y_va - m) / s, (y_te - m) / s, m, s


# --------------------------------------------------------------------------- #
# Train loop
# --------------------------------------------------------------------------- #
def train_lstm(cfg: dict) -> dict:
    set_seed(cfg["project"]["seed"])
    seed = cfg["project"]["seed"]
    torch.manual_seed(seed)

    tr = pd.read_parquet(resolve(cfg["paths"]["processed_dir"]) / "split_train.parquet")
    va = pd.read_parquet(resolve(cfg["paths"]["processed_dir"]) / "split_val.parquet")
    te = pd.read_parquet(resolve(cfg["paths"]["processed_dir"]) / "split_test.parquet")

    X_tr, y_tr = build_sequences(tr)
    X_va, y_va = build_sequences(va)
    X_te, y_te = build_sequences(te)
    log.info("sequences: train=%s val=%s test=%s", X_tr.shape, X_va.shape, X_te.shape)

    X_tr, X_va, X_te = standardise(X_tr, X_te, X_va)
    y_tr_s, y_va_s, y_te_s, y_m, y_s = y_standardise(y_tr, y_va, y_te)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMModel(input_size=len(CHANNELS), hidden_size=32, num_layers=2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    tr_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr_s))
    tr_dl = DataLoader(tr_ds, batch_size=256, shuffle=True, drop_last=True)
    va_x = torch.from_numpy(X_va).to(device)
    va_y = torch.from_numpy(y_va_s).to(device)

    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    patience, wait = 5, 0
    epochs = 20
    history = {"train": [], "val": []}

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum, n = 0.0, 0
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            tr_loss_sum += loss.item() * xb.size(0)
            n += xb.size(0)
        tr_loss = tr_loss_sum / max(1, n)

        model.eval()
        with torch.no_grad():
            va_pred = model(va_x)
            va_loss = loss_fn(va_pred, va_y).item()
        history["train"].append(tr_loss)
        history["val"].append(va_loss)
        log.info("epoch %2d | train=%.4f | val=%.4f", epoch, tr_loss, va_loss)

        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                log.info("early stopping at epoch %d", epoch)
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_pred_s = model(torch.from_numpy(X_te).to(device)).cpu().numpy()
    te_pred = te_pred_s * y_s + y_m
    mae = float(np.mean(np.abs(te_pred - y_te)))
    rmse = float(np.sqrt(np.mean((te_pred - y_te) ** 2)))
    mask = y_te != 0
    mape = float(np.mean(np.abs((y_te[mask] - te_pred[mask]) / y_te[mask])) * 100)

    return {
        "model": model,
        "history": history,
        "metrics": {"MAE": mae, "RMSE": rmse, "MAPE": mape},
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_va)),
        "n_test": int(len(X_te)),
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    out = train_lstm(cfg)
    m = out["metrics"]
    log.info("LSTM test: MAE=%.3f RMSE=%.3f MAPE=%.2f%%", m["MAE"], m["RMSE"], m["MAPE"])

    board = pd.DataFrame(
        [{"model": "LSTM (from scratch)", "MAE": m["MAE"], "RMSE": m["RMSE"], "MAPE": m["MAPE"]}]
    ).set_index("model")
    _write_report(board, out, resolve(cfg["paths"]["reports_dir"]))
    return {"board": board, "metrics": m, "history": out["history"]}


def _write_report(board: pd.DataFrame, out: dict, reports_dir) -> None:
    m = out["metrics"]
    lines = [
        "# Day 8 — LSTM from scratch (test split)",
        "",
        f"Sequences: train={out['n_train']:,} val={out['n_val']:,} test={out['n_test']:,}",
        f"Input: {SEQ_LEN} × {len(CHANNELS)} windows of {CHANNELS}",
        "",
        "| Model | MAE | RMSE | MAPE |",
        "|---|---|---|---|",
        f"| LSTM (from scratch) | {m['MAE']:.3f} | {m['RMSE']:.3f} | {m['MAPE']:.2f}% |",
        "",
        "## Compare to Day 6 classical best",
        "",
        "Day 8 target (PRD): LSTM must beat the best Day-6 classical model on RMSE. "
        "See `reports/regression_leaderboard.md` for the Day-6 number and paste the "
        "comparison into the final report.",
        "",
        "## Training trajectory",
        "",
        f"- Initial train loss: {out['history']['train'][0]:.4f}",
        f"- Final train loss:   {out['history']['train'][-1]:.4f}",
        f"- Best val loss:      {min(out['history']['val']):.4f}",
    ]
    p = reports_dir / "dl_leaderboard.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("saved %s", p)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    r = run()
    print("\nLSTM metrics:")
    print(r["board"].round(3).to_string())