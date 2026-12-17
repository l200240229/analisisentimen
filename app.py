"""FastAPI backend serving the Glassmorphism Sentiment Analysis Web App (Vercel & Local compatible)."""
import base64
import csv
import io
import json
import os
import time
import uuid
from typing import Optional

if os.name != "nt":
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn
from wordcloud import WordCloud

from model_utils import BiLSTMClassifier, clean_text, encode_texts

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

model, vocab = BiLSTMClassifier.load(MODEL_DIR)
with open(os.path.join(MODEL_DIR, "metrics.json"), "r", encoding="utf-8") as f:
    METRICS_DATA = json.load(f)

app = FastAPI(title="Analisis Sentimen Bi-LSTM — Informatika Sosial", version="2.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

BATCH_DOWNLOADS: dict[str, bytes] = {}
MAX_BATCH_CACHE = 15

ID_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "adalah", "saya", "aku", "nya", "juga", "saja", "kalau", "karena", "sudah",
    "belum", "ada", "bisa", "atau", "tapi", "tetapi", "agar", "supaya", "buat",
    "dalam", "saat", "lagi", "sekali", "banget", "sangat", "aplikasi", "bantusaku",
    "pinjaman", "online", "dana", "aja", "kok", "sih", "lah", "dong",
    "udah", "baru", "masih", "sama", "hanya", "cuma", "jadi", "mau",
    "harus", "akan", "jika", "bila", "pun", "para", "oleh", "setelah", "sebelum",
}


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


def _fig_to_data_url(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight", facecolor="#0b1120")
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _build_distribution_chart(pos_count: int, neg_count: int) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=180)
    fig.patch.set_facecolor("#0b1120")
    for ax in axes:
        ax.set_facecolor("#0b1120")

    labels = ["Positive", "Negative"]
    counts = [pos_count, neg_count]
    colors_list = ["#34d399", "#fb7185"]

    if pos_count + neg_count > 0:
        _, _, autotexts = axes[0].pie(
            counts,
            labels=labels,
            colors=colors_list,
            autopct=lambda pct: f"{pct:.1f}%",
            pctdistance=0.76,
            labeldistance=1.14,
            startangle=90,
            wedgeprops={"width": 0.48, "edgecolor": "#0b1120", "linewidth": 2.5},
            textprops={"color": "#f1f5f9", "fontsize": 10, "fontweight": "bold"},
        )
        for at in autotexts:
            at.set_color("#080b12")
            at.set_fontsize(9.5)
    axes[0].set_title("Proporsi Sentimen (%)", color="#f1f5f9", fontsize=11, fontweight="bold", pad=10)

    bars = axes[1].bar(labels, counts, color=colors_list, width=0.5)
    max_c = max(counts) if counts else 1
    axes[1].set_ylim(0, max(max_c * 1.24, 2))
    axes[1].set_ylabel("Jumlah Ulasan", color="#cbd5e1", fontsize=9.5)
    axes[1].set_title("Jumlah per Kelas Sentimen", color="#f1f5f9", fontsize=11, fontweight="bold", pad=10)
    axes[1].tick_params(colors="#cbd5e1", labelsize=9.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.2, color="#94a3b8")
    for spine in ["top", "right"]:
        axes[1].spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        axes[1].spines[spine].set_color("#334155")
    for bar, val in zip(bars, counts):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, val + max(max_c * 0.04, 0.15),
            f"{val}", ha="center", va="bottom", color="#f8fafc", fontsize=10.5, fontweight="bold"
        )

    plt.tight_layout()
    return _fig_to_data_url(fig)


def _build_wordcloud_image(texts: list[str], title: str, colormap: str, empty_msg: str) -> str:
    combined = " ".join(texts).strip()
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=170)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    ax.axis("off")

    filtered_words = [w for w in combined.split() if len(w) >= 2 and w not in ID_STOPWORDS]
    if not filtered_words:
        ax.text(
            0.5, 0.5, empty_msg,
            ha="center", va="center", color="#94a3b8", fontsize=11, fontweight="bold"
        )
        ax.set_title(title, color="#f1f5f9", fontsize=11, fontweight="bold", pad=8)
        return _fig_to_data_url(fig)

    wc = WordCloud(
        width=900,
        height=500,
        background_color="#0b1120",
        colormap=colormap,
        max_words=60,
        prefer_horizontal=0.85,
        collocations=False,
        random_state=42,
    ).generate(" ".join(filtered_words))

    ax.imshow(wc, interpolation="bilinear")
    ax.set_title(title, color="#f1f5f9", fontsize=11, fontweight="bold", pad=8)
    plt.tight_layout()
    return _fig_to_data_url(fig)


def _read_uploaded_rows(raw_bytes: bytes, filename: str) -> tuple[list[str], list[dict[str, str]]]:
    ext = os.path.splitext(filename.lower())[1]
    if ext not in {".csv", ".xlsx"}:
        raise HTTPException(
            status_code=400,
            detail="Format file tidak sesuai. Harap unggah file berformat CSV (.csv) atau Excel (.xlsx)."
        )
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File yang diunggah kosong.")

    try:
        if ext == ".csv":
            decoded = None
            for enc in ("utf-8-sig", "utf-8", "latin-1"):
                try:
                    decoded = raw_bytes.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            if decoded is None:
                raise ValueError("Encoding CSV tidak dikenali.")
            reader = csv.DictReader(io.StringIO(decoded))
            if not reader.fieldnames:
                raise HTTPException(status_code=400, detail="File CSV tidak memiliki header kolom.")
            headers = [str(h).strip() for h in reader.fieldnames if h is not None]
            rows = []
            for r in reader:
                rows.append({str(k).strip(): ("" if v is None else str(v)) for k, v in r.items() if k is not None})
            return headers, rows

        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        ws = wb.active
        iter_rows = ws.iter_rows(values_only=True)
        try:
            raw_headers = next(iter_rows)
        except StopIteration:
            raise HTTPException(status_code=400, detail="File Excel kosong.")
        headers = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(raw_headers)]
        rows = []
        for vals in iter_rows:
            row_dict = {}
            for i, h in enumerate(headers):
                v = vals[i] if i < len(vals) else ""
                row_dict[h] = "" if v is None else str(v)
            rows.append(row_dict)
        wb.close()
        return headers, rows
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"File gagal dibaca ({ext}). Pastikan isi file valid dan tidak rusak: {exc}"
        )


def _detect_text_column(headers: list[str], rows: list[dict[str, str]], requested_col: Optional[str]) -> str:
    if requested_col and requested_col.strip():
        col = requested_col.strip()
        if col not in headers:
            raise HTTPException(
                status_code=400,
                detail=f"Kolom '{col}' tidak ditemukan. Kolom tersedia: {', '.join(headers)}."
            )
        return col

    preferred = ["text", "ulasan", "review", "comment_text", "komentar", "kalimat", "content", "isi"]
    lower_map = {h.lower(): h for h in headers}
    for cand in preferred:
        if cand in lower_map:
            return lower_map[cand]

    for h in headers:
        if any(any(ch.isalpha() for ch in r.get(h, "")) for r in rows[:20]):
            return h

    raise HTTPException(
        status_code=400,
        detail="Tidak ditemukan kolom teks pada file. Pastikan ada kolom teks seperti 'text' atau 'ulasan'."
    )


@app.get("/", response_class=HTMLResponse)
async def home():
    index_path = os.path.join(TEMPLATES_DIR, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/api/metrics")
async def get_metrics():
    return METRICS_DATA


@app.get("/api/sample_csv")
async def download_sample_csv():
    sample_path = os.path.join(DATA_DIR, "sampel_ulasan_demo.csv")
    if not os.path.exists(sample_path):
        raise HTTPException(status_code=404, detail="File sampel CSV tidak ditemukan.")
    return FileResponse(
        path=sample_path,
        media_type="text/csv",
        filename="sampel_ulasan_demo.csv",
    )


@app.post("/api/predict")
async def predict_sentiment(req: PredictRequest):
    raw_text = req.text.strip()
    if not raw_text:
        raise HTTPException(status_code=400, detail="Teks ulasan tidak boleh kosong.")

    t0 = time.perf_counter()
    cleaned = clean_text(raw_text)
    if not cleaned:
        raise HTTPException(
            status_code=400,
            detail="Teks tidak mengandung kata yang dapat dianalisis setelah pembersihan."
        )

    seqs, lengths = encode_texts([cleaned], vocab, model.max_len)
    prob_pos = float(model.predict_proba(seqs, lengths)[0])
    prob_neg = 1.0 - prob_pos
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    is_pos = prob_pos >= 0.5
    label = "Positive" if is_pos else "Negative"
    confidence = (prob_pos if is_pos else prob_neg) * 100.0

    tokens_info = [
        {"word": w, "known": w in vocab}
        for w in cleaned.split()[:model.max_len]
    ]

    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned,
        "label": label,
        "star_equivalent": 5 if is_pos else 1,
        "confidence": round(confidence, 2),
        "prob_positive": round(prob_pos * 100.0, 2),
        "prob_negative": round(prob_neg * 100.0, 2),
        "tokens": tokens_info,
        "inference_ms": round(elapsed_ms, 2),
    }


@app.post("/api/predict_batch")
async def predict_batch(
    file: UploadFile = File(...),
    text_column: Optional[str] = Form(default=None),
):
    filename = file.filename or ""
    raw_bytes = await file.read()
    headers, rows = _read_uploaded_rows(raw_bytes, filename)

    if not rows:
        raise HTTPException(status_code=400, detail="File tidak memiliki baris data untuk dianalisis.")

    col = _detect_text_column(headers, rows, text_column)
    non_empty_rows = [r for r in rows if r.get(col, "").strip()]
    if not non_empty_rows:
        raise HTTPException(
            status_code=400,
            detail=f"Kolom teks '{col}' kosong seluruhnya. Harap isi minimal satu ulasan valid."
        )

    t0 = time.perf_counter()
    usable_rows = []
    raw_texts = []
    cleaned_texts = []
    for r in non_empty_rows:
        rt = r.get(col, "").strip()
        ct = clean_text(rt)
        if ct:
            usable_rows.append(r)
            raw_texts.append(rt)
            cleaned_texts.append(ct)

    if not usable_rows:
        raise HTTPException(
            status_code=400,
            detail=f"Seluruh nilai pada kolom '{col}' tidak mengandung kata valid setelah pembersihan teks."
        )

    skipped_empty = len(rows) - len(usable_rows)
    seqs, lengths = encode_texts(cleaned_texts, vocab, model.max_len)
    probs_pos = model.predict_proba(seqs, lengths).astype(float)

    labels = ["Positive" if p >= 0.5 else "Negative" for p in probs_pos]
    pos_pcts = [round(p * 100.0, 2) for p in probs_pos]
    neg_pcts = [round((1.0 - p) * 100.0, 2) for p in probs_pos]
    confs = [round((p if p >= 0.5 else 1.0 - p) * 100.0, 2) for p in probs_pos]

    # Build output CSV in memory (also returned directly in JSON for stateless serverless download)
    out_buf = io.StringIO()
    out_headers = headers + ["clean_text", "prediksi_sentimen", "prob_positive_pct", "prob_negative_pct", "confidence_pct"]
    writer = csv.writer(out_buf)
    writer.writerow(out_headers)
    for idx, r in enumerate(usable_rows):
        writer.writerow(
            [r.get(h, "") for h in headers]
            + [cleaned_texts[idx], labels[idx], pos_pcts[idx], neg_pcts[idx], confs[idx]]
        )
    csv_text = out_buf.getvalue()

    batch_id = uuid.uuid4().hex[:12]
    if len(BATCH_DOWNLOADS) >= MAX_BATCH_CACHE:
        oldest_key = next(iter(BATCH_DOWNLOADS))
        BATCH_DOWNLOADS.pop(oldest_key, None)
    BATCH_DOWNLOADS[batch_id] = csv_text.encode("utf-8-sig")

    pos_texts = [ct for ct, lbl in zip(cleaned_texts, labels) if lbl == "Positive"]
    neg_texts = [ct for ct, lbl in zip(cleaned_texts, labels) if lbl == "Negative"]
    pos_count = len(pos_texts)
    neg_count = len(neg_texts)
    total_valid = len(labels)

    dist_chart = _build_distribution_chart(pos_count, neg_count)
    wc_pos = _build_wordcloud_image(
        pos_texts, "WordCloud Ulasan Positive", "YlGn",
        "Tidak ada ulasan Positive pada file ini"
    )
    wc_neg = _build_wordcloud_image(
        neg_texts, "WordCloud Ulasan Negative", "OrRd",
        "Tidak ada ulasan Negative pada file ini"
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    preview_rows = [
        {
            "no": idx + 1,
            "raw_text": raw_texts[idx],
            "clean_text": cleaned_texts[idx],
            "label": labels[idx],
            "prob_positive": pos_pcts[idx],
            "prob_negative": neg_pcts[idx],
            "confidence": confs[idx],
        }
        for idx in range(min(100, total_valid))
    ]

    return {
        "batch_id": batch_id,
        "filename": filename,
        "text_column_used": col,
        "available_columns": headers,
        "csv_content": csv_text,
        "summary": {
            "total_rows": len(rows),
            "valid_rows": total_valid,
            "skipped_empty": skipped_empty,
            "positive_count": pos_count,
            "negative_count": neg_count,
            "positive_pct": round(pos_count / total_valid * 100.0, 2),
            "negative_pct": round(neg_count / total_valid * 100.0, 2),
            "avg_confidence": round(float(np.mean(confs)), 2),
            "inference_ms": round(elapsed_ms, 2),
        },
        "preview_rows": preview_rows,
        "charts": {
            "distribution": dist_chart,
            "wordcloud_positive": wc_pos,
            "wordcloud_negative": wc_neg,
        },
    }


@app.get("/api/download_batch/{batch_id}")
async def download_batch_csv(batch_id: str):
    if batch_id not in BATCH_DOWNLOADS:
        raise HTTPException(status_code=404, detail="Hasil batch tidak ditemukan atau sudah kedaluwarsa.")
    return Response(
        content=BATCH_DOWNLOADS[batch_id],
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="hasil_prediksi_sentimen.csv"'},
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
