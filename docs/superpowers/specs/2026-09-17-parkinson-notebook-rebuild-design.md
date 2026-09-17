# Design: Rebuild Pipeline parkinson.ipynb (dari nol)

Tanggal: 2026-09-17
Status: Disetujui user

## Konteks & Tujuan

Membuat ulang pipeline eksperimen paper "Deteksi Parkinson berbasis citra tulisan tangan NewHandPD dengan MobileNetV4 + Explainable AI" sebagai notebook baru `parkinson.ipynb`, **ditulis dari nol** berdasarkan `docs/paper/Metodologi.tex` (bukan menyalin notebook lama). Notebook lama `parkinson_mobilenetv4_pipeline.ipynb` hanya menjadi referensi validasi (hasil seharusnya sebanding), bukan sumber kode.

## Keputusan User

1. Tulis ulang dari nol (bukan salin/rapikan notebook lama).
2. Latih 3 model: MobileNetV4-Conv-Medium (utama) + MobileNetV2 + EfficientNetV2-S (baseline, sesuai 3.5.1).
3. Split subject-wise 70/15/15 (GroupShuffleSplit, seed 42), sebelum preprocessing.
4. Lengkap: EDA + benchmark inferensi + Grad-CAM.
5. Setelah file dibuat, jalankan notebook penuh di GPU lokal (GTX 1650 Ti) untuk verifikasi.
6. Augmentasi on-the-fly (bukan ekspansi fisik dataset).

## Struktur Notebook (sel markdown ↔ subbab Metodologi.tex)

| # | Bagian | Referensi |
|---|--------|-----------|
| 1 | Judul & deskripsi alur | — |
| 2 | Import library, seed 42, device, config dataclass | Tabel 3.3 |
| 3 | Load dataset NewHandPD dari `./dataset` (528 citra), parse metadata (label dari folder, subject dari token setelah `-`), assert Tabel 3.1 | 3.2 |
| 4 | Split subject-wise 70/15/15 + assert no-leakage | 3.2 |
| 5 | Preprocessing: HT separation (threshold HSV biru) → Histogram Equalization per channel RGB → resize 256×256×3 + normalisasi [0,1], cache in-memory | 3.3 |
| 6 | Augmentasi train-only: HFlip 0.5, rotasi ±15°, brightness 0.8–1.2, zoom 0.9–1.1 | 3.4, Tabel 3.2 |
| 7 | EDA: distribusi kelas×pola×split, grid sampel 4 kombinasi, variasi dimensi, efek tiap tahap preprocessing, verifikasi visual augmentasi | 3.2–3.4 |
| 8 | Dataset & DataLoader (batch 32, num_workers=0 di Windows) | 3.6 |
| 9 | Model: backbone timm ImageNet-1k + head identik GAP → Dense(256)+ReLU → Dropout(0.5) → Dense(1) | 3.5 |
| 10 | Training 2 tahap: (1) frozen backbone 15 epoch, (2) unfreeze 2 blok teratas + lr×0.1 selama 35 epoch; AdamW lr=0.001 β=(0.9,0.999), ReduceLROnPlateau(0.5, patience 5), BCE, early stopping patience 10 (val_loss), AMP bfloat16 | 3.6, Tabel 3.3 |
| 11 | Evaluasi test set: Accuracy/Precision/Recall/F1/AUC-ROC + confusion matrix + kurva ROC, tabel perbandingan 3 model + learning curves | 3.7 |
| 12 | Benchmark inferensi: latensi batch=1, throughput batch=32, jumlah parameter | 3.5.2 (dimensi efisiensi) |
| 13 | Grad-CAM: layer conv spasial terakhir backbone, colormap JET, sampel TP/TN + prediksi salah | 3.8 |

## Keputusan Teknis

- **Threshold HSV biru** (tidak di-spec paper): H=[90,140], S=[30,255], V=[40,255].
- **Loss**: BCEWithLogitsLoss (logits, tanpa sigmoid di forward) untuk stabilitas numerik; sigmoid hanya saat inference.
- **AMP bfloat16**: agar EfficientNetV2-S (20.5M param) muat VRAM 4GB; protokol identik ketiga model.
- **LR fine-tuning = 0.1 × LR** pada backbone ter-unfreeze (praktik umum transfer learning).
- **Bobot terbaik** berdasarkan val_loss terendah, disimpan ke `outputs/<nama>_best.pt`.
- **Preprocess cache in-memory** (dict path → array): HT/HE dihitung sekali, tidak per epoch.
- **Environment**: venv `ml-env` (torch 2.11.0+cu128, timm 1.0.28, Python 3.13.7), kernel "Python (ml-env)".
- **Backbone timm**: `mobilenetv4_conv_medium.e500_r256_in1k`, `mobilenetv2_100.ra_in1k`, `tf_efficientnetv2_s.in1k`.

## Verifikasi

- Assertion bawaan: total 528 citra (280 Sehat / 248 Parkinson, 66 subjek), split tanpa subjek tumpang tindih, head output shape.
- Run penuh notebook end-to-end di GPU lokal; training 3 model selesai tanpa error; metrik & Grad-CAM dihasilkan.

## Out of Scope

- McNemar significance test, k-fold CV, hyperparameter tuning (paper: eksplisit tidak dilakukan).
- Varian lain (Conv-S/L, Hybrid) — hanya 3 model sesuai metodologi.
- Colab version — notebook lokal.
