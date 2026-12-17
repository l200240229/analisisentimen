# Analisis Sentimen Ulasan Aplikasi BantuSaku (Bi-LSTM)

Aplikasi web analisis sentimen berbasis **Deep Learning Bidirectional LSTM (Bi-LSTM)** untuk tugas mata kuliah **Informatika Sosial** (Bintang 5 = `Positive`, Bintang 1 = `Negative`).

## Fitur Utama
- **Prediksi Teks Tunggal + Confidence Score:** Menampilkan label `POSITIVE`/`NEGATIVE`, tingkat keyakinan, serta *progress bar* probabilitas kedua kelas dan hasil *data cleaning*.
- **Batch Prediction (Upload CSV/Excel & Download CSV):** Unggah banyak ulasan sekaligus, lihat pratinjau hasil di web, dan unduh file CSV hasil prediksi.
- **Dashboard Visualisasi Otomatis:** Menampilkan Pie/Donut Chart, Bar Chart, serta WordCloud terpisah untuk ulasan `Positive` dan `Negative`.
- **Evaluasi Model:** Menyajikan Confusion Matrix (`Accuracy 90.62%`, `Weighted Precision 90.65%`, `Weighted Recall 90.62%`, `Weighted F1 90.63%`) pada 160 data uji.

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
python app.py
```
Buka `http://127.0.0.1:8000` dan gunakan `data/sampel_ulasan_demo.csv` (50 baris ulasan) untuk demo.

## Deploy ke Vercel
Repositori ini sudah dilengkapi `api/index.py`, `vercel.json`, dan `requirements.txt` ringan (< 250 MB limit Vercel). Cukup hubungkan repo GitHub ke Vercel dan klik **Deploy**.
