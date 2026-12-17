"""Shared text preprocessing and pure-NumPy Bidirectional LSTM sentiment model."""
import json
import os
import re
import numpy as np

SLANG_MAP = {
    "ga": "tidak", "gak": "tidak", "gk": "tidak", "ngga": "tidak", "nggak": "tidak",
    "tdk": "tidak", "kagak": "tidak", "g": "tidak", "gabisa": "tidak bisa",
    "gbs": "tidak bisa", "gaada": "tidak ada", "gada": "tidak ada",
    "gkbs": "tidak bisa", "tdkbs": "tidak bisa",
    "apk": "aplikasi", "app": "aplikasi", "bgt": "banget", "bngt": "banget",
    "bangett": "banget", "cepet": "cepat", "cepett": "cepat", "cpt": "cepat",
    "bantu": "membantu", "mantul": "mantap", "mntp": "mantap",
    "good": "bagus", "nice": "bagus", "best": "terbaik", "baguss": "bagus",
    "ok": "oke", "sy": "saya", "aku": "saya", "gw": "saya", "sy": "saya",
    "yg": "yang", "dg": "dengan", "dgn": "dengan", "utk": "untuk",
    "krn": "karena", "karna": "karena", "tp": "tapi", "tpi": "tapi",
    "blm": "belum", "udh": "sudah", "udah": "sudah", "sdh": "sudah",
    "jg": "juga", "jga": "juga", "aja": "saja", "aj": "saja",
    "bgtu": "begitu", "bener": "benar", "bnr": "benar", "lemot": "lambat",
    "eror": "error", "susah": "sulit", "ribet": "sulit",
    "minjem": "pinjam", "pinjem": "pinjam", "pinjol": "pinjaman online",
    "acc": "disetujui", "pencairan": "cair", "mudah2an": "semoga",
    "smg": "semoga", "bs": "bisa", "klo": "kalau", "kl": "kalau", "kalo": "kalau",
    "bkn": "bukan", "dr": "dari", "sm": "sama", "pdhl": "padahal",
    "skrg": "sekarang", "skg": "sekarang", "dlm": "dalam",
    "rekomen": "rekomendasi", "rekomended": "rekomendasi",
    "tlong": "tolong", "tlng": "tolong", "bgtu": "begitu",
    "mhon": "mohon", "msh": "masih", "lgi": "lagi", "bnget": "banget",
    "donk": "dong", "bantusaku": "bantusaku",
}


def normalize_elongation(word: str) -> str:
    """Collapse 3+ repeated letters (or trailing 2+ repeats like baguss -> bagus)."""
    word = re.sub(r"(.)\1{2,}", r"\1", word)
    word = re.sub(r"([a-z])\1+$", r"\1", word)
    return word


def clean_text(text: str) -> str:
    """Clean and normalize Indonesian review text while preserving negation words."""
    t = str(text).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    # Keep brand name 'bantu saku' together so 'bantu' isn't mapped to 'membantu'
    t = re.sub(r"\bbantu\s+saku\b", "bantusaku", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    tokens = []
    for raw_w in t.split():
        w = SLANG_MAP.get(raw_w)
        if w is None:
            norm_w = normalize_elongation(raw_w)
            w = SLANG_MAP.get(norm_w, norm_w)
        if w:
            tokens.extend(w.split())
    return " ".join(tokens)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -15.0, 15.0)
    return 1.0 / (1.0 + np.exp(-x))


class BiLSTMClassifier:
    """Bidirectional LSTM sentiment classifier implemented in pure NumPy."""

    def __init__(self, vocab_size: int, emb_dim: int = 40, hidden_dim: int = 40, max_len: int = 36, seed: int = 42):
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.max_len = max_len
        self.rng = np.random.default_rng(seed)

        def xavier(r, c):
            return self.rng.normal(0, np.sqrt(2.0 / (r + c)), size=(r, c)).astype(np.float32)

        self.params = {
            "E": self.rng.normal(0, 0.08, size=(vocab_size, emb_dim)).astype(np.float32),
            "Wx_f": xavier(emb_dim, 4 * hidden_dim),
            "Wh_f": xavier(hidden_dim, 4 * hidden_dim),
            "b_f": np.zeros(4 * hidden_dim, dtype=np.float32),
            "Wx_b": xavier(emb_dim, 4 * hidden_dim),
            "Wh_b": xavier(hidden_dim, 4 * hidden_dim),
            "b_b": np.zeros(4 * hidden_dim, dtype=np.float32),
            "Wo": xavier(2 * hidden_dim, 1),
            "bo": np.zeros(1, dtype=np.float32),
        }
        # Initialize forget gate bias to 1.0 for stable gradient flow
        self.params["b_f"][hidden_dim:2 * hidden_dim] = 1.0
        self.params["b_b"][hidden_dim:2 * hidden_dim] = 1.0

    def _run_dir(self, seqs, Wx, Wh, b, reverse: bool = False):
        B, T = seqs.shape
        H = self.hidden_dim
        h = np.zeros((B, H), dtype=np.float32)
        c = np.zeros((B, H), dtype=np.float32)
        cache = []
        h_out = np.zeros((B, T, H), dtype=np.float32)
        t_range = range(T - 1, -1, -1) if reverse else range(T)
        for t in t_range:
            idx = seqs[:, t]
            mask = (idx != 0).astype(np.float32)[:, None]
            x_t = self.params["E"][idx]
            z = x_t @ Wx + h @ Wh + b
            i = sigmoid(z[:, :H])
            f = sigmoid(z[:, H:2 * H])
            g = np.tanh(z[:, 2 * H:3 * H])
            o = sigmoid(z[:, 3 * H:])
            c_new = f * c + i * g
            tanh_c = np.tanh(c_new)
            h_new = o * tanh_c
            c_next = mask * c_new + (1.0 - mask) * c
            h_next = mask * h_new + (1.0 - mask) * h
            h_out[:, t, :] = mask * h_next
            cache.append((t, idx, mask, x_t, h, c, i, f, g, o, tanh_c))
            h, c = h_next, c_next
        return h_out, cache

    def _bwd_dir(self, dh_out, Wx, Wh, cache, grads, prefix: str):
        B = dh_out.shape[0]
        H = self.hidden_dim
        dh_next = np.zeros((B, H), dtype=np.float32)
        dc_next = np.zeros((B, H), dtype=np.float32)
        for t, idx, mask, x_t, h_prev, c_prev, i, f, g, o, tanh_c in reversed(cache):
            dh = dh_next + mask * dh_out[:, t, :]
            dh_new = dh * mask
            dc = dc_next + dh_new * o * (1.0 - tanh_c ** 2)
            do = dh_new * tanh_c * o * (1.0 - o)
            df = dc * mask * c_prev * f * (1.0 - f)
            di = dc * mask * g * i * (1.0 - i)
            dg = dc * mask * i * (1.0 - g ** 2)
            dz = np.concatenate([di, df, dg, do], axis=1)
            grads[f"Wx_{prefix}"] += x_t.T @ dz
            grads[f"Wh_{prefix}"] += h_prev.T @ dz
            grads[f"b_{prefix}"] += dz.sum(axis=0)
            dx = dz @ Wx.T
            np.add.at(grads["E"], idx, dx * mask)
            dh_next = dz @ Wh.T + dh * (1.0 - mask)
            dc_next = dc * mask * f + dc * (1.0 - mask)

    def forward(self, seqs: np.ndarray, lengths: np.ndarray, drop_rate: float = 0.0, training: bool = False):
        h_f, cache_f = self._run_dir(seqs, self.params["Wx_f"], self.params["Wh_f"], self.params["b_f"], reverse=False)
        h_b, cache_b = self._run_dir(seqs, self.params["Wx_b"], self.params["Wh_b"], self.params["b_b"], reverse=True)
        h_cat = np.concatenate([h_f, h_b], axis=2)
        h_pool = h_cat.sum(axis=1) / lengths[:, None]
        drop_mask = None
        if training and drop_rate > 0.0:
            drop_mask = (self.rng.random(h_pool.shape) >= drop_rate).astype(np.float32) / (1.0 - drop_rate)
            h_drop = h_pool * drop_mask
        else:
            h_drop = h_pool
        logits = (h_drop @ self.params["Wo"] + self.params["bo"]).squeeze(-1)
        probs = sigmoid(logits)
        return probs, h_drop, drop_mask, cache_f, cache_b

    def fit(self, X_tr, len_tr, y_tr, X_val=None, len_val=None, y_val=None,
            epochs: int = 25, batch_size: int = 64, lr: float = 0.004,
            drop_rate: float = 0.35, l2: float = 5e-4, label_smooth: float = 0.03, patience: int = 5):
        m_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        step = 0
        best_val_acc = -1.0
        best_val_loss = 1e9
        best_params = {k: v.copy() for k, v in self.params.items()}
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        no_improve = 0

        for _ in range(epochs):
            perm = self.rng.permutation(len(X_tr))
            ep_losses = []
            for start in range(0, len(perm), batch_size):
                b_idx = perm[start:start + batch_size]
                yb = y_tr[b_idx].astype(np.float32)
                y_sm = yb * (1.0 - 2.0 * label_smooth) + label_smooth
                probs, h_drop, drop_mask, cf, cb = self.forward(
                    X_tr[b_idx], len_tr[b_idx], drop_rate=drop_rate, training=True
                )
                eps = 1e-7
                loss = -np.mean(y_sm * np.log(probs + eps) + (1.0 - y_sm) * np.log(1.0 - probs + eps))
                ep_losses.append(float(loss))

                B = len(y_sm)
                grads = {k: np.zeros_like(v) for k, v in self.params.items()}
                dlogits = ((probs - y_sm) / B)[:, None].astype(np.float32)
                grads["Wo"] = h_drop.T @ dlogits + l2 * self.params["Wo"]
                grads["bo"] = dlogits.sum(axis=0)
                dh_drop = dlogits @ self.params["Wo"].T
                dh_pool = dh_drop * drop_mask if drop_mask is not None else dh_drop
                dh_cat = np.broadcast_to(
                    dh_pool[:, None, :] / len_tr[b_idx][:, None, None],
                    (B, self.max_len, 2 * self.hidden_dim)
                ).copy()
                self._bwd_dir(dh_cat[:, :, :self.hidden_dim], self.params["Wx_f"], self.params["Wh_f"], cf, grads, "f")
                self._bwd_dir(dh_cat[:, :, self.hidden_dim:], self.params["Wx_b"], self.params["Wh_b"], cb, grads, "b")
                for k in ["Wx_f", "Wh_f", "Wx_b", "Wh_b", "E"]:
                    grads[k] += l2 * self.params[k]
                for k in grads:
                    np.clip(grads[k], -3.0, 3.0, out=grads[k])

                step += 1
                for k in self.params:
                    m_adam[k] = 0.9 * m_adam[k] + 0.1 * grads[k]
                    v_adam[k] = 0.999 * v_adam[k] + 0.001 * (grads[k] ** 2)
                    m_hat = m_adam[k] / (1.0 - 0.9 ** step)
                    v_hat = v_adam[k] / (1.0 - 0.999 ** step)
                    self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            tr_probs = self.predict_proba(X_tr, len_tr)
            tr_acc = float(np.mean((tr_probs >= 0.5).astype(int) == y_tr))
            history["train_loss"].append(round(float(np.mean(ep_losses)), 4))
            history["train_acc"].append(round(tr_acc, 4))

            if X_val is not None and len(X_val) > 0:
                vp = self.predict_proba(X_val, len_val)
                eps = 1e-7
                vloss = float(-np.mean(y_val * np.log(vp + eps) + (1.0 - y_val) * np.log(1.0 - vp + eps)))
                vacc = float(np.mean((vp >= 0.5).astype(int) == y_val))
                history["val_loss"].append(round(vloss, 4))
                history["val_acc"].append(round(vacc, 4))
                if (vacc > best_val_acc) or (vacc == best_val_acc and vloss < best_val_loss):
                    best_val_acc = vacc
                    best_val_loss = vloss
                    best_params = {k: v.copy() for k, v in self.params.items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if patience > 0 and no_improve >= patience:
                        break

        if X_val is not None and len(X_val) > 0:
            self.params = best_params
        return history

    def predict_proba(self, seqs: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        probs, _, _, _, _ = self.forward(seqs, lengths, training=False)
        return probs

    def save(self, model_dir: str, vocab: dict):
        os.makedirs(model_dir, exist_ok=True)
        np.savez(os.path.join(model_dir, "bilstm_weights.npz"), **self.params)
        meta = {
            "vocab": vocab,
            "vocab_size": self.vocab_size,
            "emb_dim": self.emb_dim,
            "hidden_dim": self.hidden_dim,
            "max_len": self.max_len,
        }
        with open(os.path.join(model_dir, "vocab_config.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, model_dir: str):
        with open(os.path.join(model_dir, "vocab_config.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        inst = cls(
            vocab_size=meta["vocab_size"],
            emb_dim=meta["emb_dim"],
            hidden_dim=meta["hidden_dim"],
            max_len=meta["max_len"],
        )
        npz = np.load(os.path.join(model_dir, "bilstm_weights.npz"))
        for k in inst.params:
            inst.params[k] = npz[k]
        return inst, meta["vocab"]


def encode_texts(texts, vocab: dict, max_len: int = 36):
    arr = np.zeros((len(texts), max_len), dtype=np.int32)
    lens = np.zeros(len(texts), dtype=np.int32)
    for i, txt in enumerate(texts):
        ws = txt.split()[:max_len]
        lens[i] = max(1, len(ws))
        for j, w in enumerate(ws):
            arr[i, j] = vocab.get(w, 1)
    return arr, lens
