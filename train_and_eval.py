"""Train and evaluate the Bidirectional LSTM sentiment classifier on Bintang 1 & 5 reviews."""
import json
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from model_utils import BiLSTMClassifier, clean_text, encode_texts

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

SRC_OUT = r"c:\Users\andik\OneDrive\Documents\TEKNIK INFORMATIKA\semester 5\Informatika sosial\Tugas Kelompok Scraping\output"
b1_src = os.path.join(SRC_OUT, "C_Kelompok 7_Yoga Andika Hanryant Pratama_Bintang1.xlsx")
b5_src = os.path.join(SRC_OUT, "C_Kelompok 7_Yoga Andika Hanryant Pratama_Bintang5.xlsx")
b1_dst = os.path.join(DATA_DIR, "Bintang1.xlsx")
b5_dst = os.path.join(DATA_DIR, "Bintang5.xlsx")
if not os.path.exists(b1_dst):
    shutil.copy2(b1_src, b1_dst)
if not os.path.exists(b5_dst):
    shutil.copy2(b5_src, b5_dst)

df1 = pd.read_excel(b1_dst)
df1["label"] = 0  # Negative
df1["sentiment"] = "Negative"
df5 = pd.read_excel(b5_dst)
df5["label"] = 1  # Positive
df5["sentiment"] = "Positive"

raw_df = pd.concat([df1, df5], ignore_index=True)
raw_count = len(raw_df)

# Data cleaning
raw_df["clean_text"] = raw_df["text"].apply(clean_text)
df_valid = raw_df[raw_df["clean_text"].str.len() >= 3].copy()

counts = df_valid.groupby(["clean_text", "label"]).size().unstack(fill_value=0)
ambiguous = set(counts[counts[0] == counts[1]].index)
majority_map = {
    txt: (0 if row[0] > row[1] else 1)
    for txt, row in counts.iterrows()
    if row[0] != row[1]
}
df_clean = df_valid[~df_valid["clean_text"].isin(ambiguous)].copy()
df_clean["label"] = df_clean["clean_text"].map(majority_map)
df_clean["sentiment"] = df_clean["label"].map({0: "Negative", 1: "Positive"})
df_clean = df_clean.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)

df_clean[["text", "clean_text", "rating", "label", "sentiment"]].to_csv(
    os.path.join(DATA_DIR, "cleaned_reviews.csv"), index=False, encoding="utf-8"
)

# 80/20 Train/Test split, then 85/15 Train_sub/Val inside Train (no test leakage)
X_all = df_clean["clean_text"].tolist()
y_all = df_clean["label"].to_numpy(dtype=np.int64)

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_all, y_all, test_size=0.20, random_state=42, stratify=y_all
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.15, random_state=42, stratify=y_train_full
)

vocab = {"<PAD>": 0, "<UNK>": 1}
for txt in X_train_full:
    for w in txt.split():
        if w not in vocab:
            vocab[w] = len(vocab)

MAX_LEN = 36
X_tr_seq, len_tr = encode_texts(X_train, vocab, MAX_LEN)
X_val_seq, len_val = encode_texts(X_val, vocab, MAX_LEN)
X_te_seq, len_te = encode_texts(X_test, vocab, MAX_LEN)

model = BiLSTMClassifier(vocab_size=len(vocab), emb_dim=40, hidden_dim=40, max_len=MAX_LEN, seed=42)
history = model.fit(
    X_tr_seq, len_tr, y_train,
    X_val=X_val_seq, len_val=len_val, y_val=y_val,
    epochs=25, batch_size=64, lr=0.004, drop_rate=0.35, l2=5e-4, label_smooth=0.03, patience=5
)

# Evaluate on held-out Test Set
y_prob = model.predict_proba(X_te_seq, len_te)
y_pred = (y_prob >= 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

acc = accuracy_score(y_test, y_pred)
prec_neg = precision_score(y_test, y_pred, pos_label=0)
rec_neg = recall_score(y_test, y_pred, pos_label=0)
f1_neg = f1_score(y_test, y_pred, pos_label=0)
prec_pos = precision_score(y_test, y_pred, pos_label=1)
rec_pos = recall_score(y_test, y_pred, pos_label=1)
f1_pos = f1_score(y_test, y_pred, pos_label=1)
prec_w = precision_score(y_test, y_pred, average="weighted")
rec_w = recall_score(y_test, y_pred, average="weighted")
f1_w = f1_score(y_test, y_pred, average="weighted")

print(f"Raw rows: {raw_count} -> Clean rows: {len(df_clean)} (Neg: {(y_all==0).sum()}, Pos: {(y_all==1).sum()})")
print(f"Vocab size: {len(vocab)} | Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
print(f"Test Accuracy: {acc:.4f} | Weighted Precision: {prec_w:.4f} | Weighted Recall: {rec_w:.4f} | Weighted F1: {f1_w:.4f}")
print("Confusion Matrix:\n", cm)
print(classification_report(y_test, y_pred, target_names=["Negative (0)", "Positive (1)"], digits=4))

# Save model & metrics
model.save(MODEL_DIR, vocab)

sample_tests = []
for raw_txt, yt, yp, pr in list(zip(X_test, y_test, y_pred, y_prob))[:12]:
    sample_tests.append({
        "clean_text": raw_txt,
        "actual": "Positive" if yt == 1 else "Negative",
        "predicted": "Positive" if yp == 1 else "Negative",
        "prob_positive": round(float(pr) * 100, 2),
        "prob_negative": round((1.0 - float(pr)) * 100, 2),
        "correct": bool(yt == yp),
    })

metrics_payload = {
    "architecture": "Bidirectional LSTM (Bi-LSTM)",
    "framework": "Pure NumPy Deep Learning (Custom BPTT + Adam)",
    "embedding_dim": 40,
    "hidden_dim_per_dir": 40,
    "vocab_size": len(vocab),
    "max_seq_len": MAX_LEN,
    "dataset": {
        "raw_rows": int(raw_count),
        "clean_rows": int(len(df_clean)),
        "negative_rows": int((y_all == 0).sum()),
        "positive_rows": int((y_all == 1).sum()),
        "ambiguous_dropped": int(len(ambiguous)),
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
    },
    "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    "metrics": {
        "accuracy": round(float(acc) * 100, 2),
        "precision_negative": round(float(prec_neg) * 100, 2),
        "recall_negative": round(float(rec_neg) * 100, 2),
        "f1_negative": round(float(f1_neg) * 100, 2),
        "precision_positive": round(float(prec_pos) * 100, 2),
        "recall_positive": round(float(rec_pos) * 100, 2),
        "f1_positive": round(float(f1_pos) * 100, 2),
        "precision_weighted": round(float(prec_w) * 100, 2),
        "recall_weighted": round(float(rec_w) * 100, 2),
        "f1_weighted": round(float(f1_w) * 100, 2),
    },
    "history": history,
    "sample_test_predictions": sample_tests,
}
with open(os.path.join(MODEL_DIR, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

# Save visual Confusion Matrix + Learning Curves chart
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=220)
fig.patch.set_facecolor("#0f172a")
for ax in axes:
    ax.set_facecolor("#0f172a")

sns.heatmap(
    cm, annot=True, fmt="d", cmap="YlGnBu", cbar=False, ax=axes[0],
    xticklabels=["Pred: Negative (0)", "Pred: Positive (1)"],
    yticklabels=["Aktual: Negative (0)", "Aktual: Positive (1)"],
    annot_kws={"size": 14, "weight": "bold"}
)
axes[0].tick_params(axis="both", colors="#e2e8f0", labelsize=9.5)
axes[0].tick_params(axis="y", rotation=0)
axes[0].set_title(f"Confusion Matrix Bi-LSTM (Acc: {acc*100:.2f}%)", color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
axes[0].set_xlabel("Prediksi Model", color="#cbd5e1", fontsize=10, labelpad=8)
axes[0].set_ylabel("Label Aktual", color="#cbd5e1", fontsize=10, labelpad=8)

epochs_x = range(1, len(history["train_acc"]) + 1)
axes[1].plot(epochs_x, [a * 100 for a in history["train_acc"]], color="#38bdf8", lw=2.2, label="Train Accuracy")
axes[1].plot(epochs_x, [a * 100 for a in history["val_acc"]], color="#34d399", lw=2.2, linestyle="--", label="Val Accuracy")
axes[1].set_title("Kurva Akurasi Pelatihan Bi-LSTM", color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
axes[1].set_xlabel("Epoch", color="#cbd5e1", fontsize=10)
axes[1].set_ylabel("Accuracy (%)", color="#cbd5e1", fontsize=10)
axes[1].tick_params(colors="#cbd5e1")
axes[1].grid(True, linestyle="--", alpha=0.2, color="#94a3b8")
axes[1].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")

plt.tight_layout()
plt.savefig(os.path.join(STATIC_DIR, "confusion_matrix.png"), dpi=220, bbox_inches="tight", facecolor="#0f172a")
plt.close()

# Unseen sentence verification
unseen = [
    "aplikasi sangat membantu dan proses cepat sekali",
    "sangat kecewa aplikasinya jelek dan gabisa minjem",
    "bunga terlalu tinggi penipu tidak jelas",
    "mantap banget pencairan cepat ga ribet",
    "pelayanan buruk error terus susah login",
    "terima kasih bantu saku sangat berguna buat kebutuhan mendesak",
    "bagus banget rekomended buat pinjam dana",
    "parah banget baru download langsung error gabisa dibuka",
    "cs bantu saku suka ngancam dan intimidasi nasabah",
    "prosesnya cepett bangett dan langsung cair",
]
u_clean = [clean_text(s) for s in unseen]
u_seq, u_len = encode_texts(u_clean, vocab, MAX_LEN)
u_prob = model.predict_proba(u_seq, u_len)
print("\n=== Unseen Verification ===")
for s, pr in zip(unseen, u_prob):
    lbl = "POSITIVE" if pr >= 0.5 else "NEGATIVE"
    pct = pr * 100 if pr >= 0.5 else (1 - pr) * 100
    print(f"[{lbl:8s} {pct:5.1f}%] {s}")
