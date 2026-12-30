# MobileNetV4 and Explainable AI for Handwriting Image-Based Parkinson Disease Detection
Kode eksperimen untuk paper *MobileNetV4 and Explainable AI for Handwriting Image-Based Parkinson Disease Detection*. MobileNetV4-Conv-Medium dilatih pada dataset NewHandPD dengan transfer learning dua tahap, lalu dibandingkan dengan MobileNetV2, MobileNetV3-Large, dan EfficientNetV2-S.

**Dataset:** [NewHandPD (UNESP)](https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/)

## Notebooks

| Notebook | Isi | Bagian paper |
|---|---|---|
| `parkinson_final.ipynb` | Grid search, training final, evaluasi, benchmark latency, Grad-CAM | Tabel hyperparameter, classification report, confusion matrix, parameter dan latency |
| `parkinson_final_multiseed.ipynb` | Training final diulang 3 kali, metrik macro, uji McNemar, Grad-CAM | Tabel per pola gambar, tabel perbandingan model, p-value McNemar |

Kedua notebook memakai split, preprocessing, arsitektur, dan fungsi training yang sama. Log training per epoch-nya identik.

- Meski namanya "multiseed", ketiga run memakai seed 42 dan menghasilkan bobot yang sama. Notebook ini menguji reproducibility, bukan variasi antar-seed.
- `parkinson_final_multiseed.ipynb` tidak menjalankan grid search. Hyperparameter terbaik ditulis langsung di `BEST_HP`.
- Notebook eksperimen lain diarsipkan di `experiments.zip` dan bukan sumber angka paper. Arsip itu juga berisi `parkinson_final.ipynb` versi lain, jadi jangan menimpa notebook di root saat mengekstraknya.

## Results

Data uji: 126 citra dari 14 subjek. Precision, recall, dan F1 adalah rata-rata macro.

| Model | Accuracy | Precision | Recall | F1 | AUC | Parameter (juta) | Latency (ms) | p McNemar vs MobileNetV4 |
|---|---|---|---|---|---|---|---|---|
| MobileNetV4-Conv-Medium | 96.03 | 96.32 | 96.03 | 96.03 | 0.999 | 8.76 | 21.0 | - |
| MobileNetV2 | 90.48 | 90.64 | 90.48 | 90.47 | 0.967 | 2.55 | 12.8 | 0.0923 |
| MobileNetV3-Large | 96.03 | 96.14 | 96.03 | 96.03 | 0.992 | 4.53 | 14.5 | 1.0000 |
| EfficientNetV2-S | 94.44 | 94.73 | 94.44 | 94.44 | 0.996 | 22.61 | 38.9 | 0.7266 |

Perbedaan accuracy MobileNetV4 dengan ketiga model lain tidak signifikan pada α = 0.05. Latency diukur untuk satu citra di NVIDIA GeForce GTX 1650 Ti.

MobileNetV4 per pola gambar:

| Pola | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Spiral | 96.43 | 96.67 | 96.43 | 96.42 | 0.999 |
| Meander | 100.00 | 100.00 | 100.00 | 100.00 | 1.000 |
| Circle | 78.57 | 85.00 | 78.57 | 77.54 | 0.959 |

## Pipeline

```mermaid
flowchart TD
    A[NewHandPD: 594 citra, 66 subjek] --> B[Split per subjek]
    B --> C[Data latih: 468 citra, 52 subjek]
    B --> D[Data uji: 126 citra, 14 subjek]
    C --> E[Pemisahan tulisan tangan dan resize 256x256]
    D --> F[Pemisahan tulisan tangan dan resize 256x256]
    E --> G[Grid search MobileNetV4, 5 fold]
    G --> H[Training final 4 model]
    E --> H
    H --> I[Evaluasi, McNemar, latency]
    F --> I
    I --> J[Grad-CAM]
```

1. **Split.** `StratifiedGroupKFold` pada tingkat subjek dengan `SPLIT_SEED = 42`. Semua citra dari satu subjek berada di partisi yang sama.
2. **Pemisahan tulisan tangan.** Piksel biru diambil dengan threshold HSV `(90, 30, 40)` sampai `(140, 255, 255)`, lalu opening, closing, dan median filter 3x3. Sisanya menjadi putih.
3. **Resize dan normalisasi.** Citra diubah ke 256x256, lalu dinormalisasi dengan mean dan std ImageNet.
4. **Augmentasi.** Hanya pada data latih: horizontal flip 0.5, rotasi ±15°, zoom 0.9 sampai 1.1.
5. **Grid search.** 24 konfigurasi x 5 fold untuk MobileNetV4. Tiap training berjalan 10 epoch Tahap 1 dan 15 epoch Tahap 2. Konfigurasi terpilih: AdamW, learning rate `1e-2`, dropout 0.4.
6. **Training final.** Data latih dibagi lagi per subjek dan fold pertama menjadi data validasi (90 citra). Keempat model memakai hyperparameter yang sama.
7. **Evaluasi.** Metrik per pola dan gabungan, confusion matrix, ROC, McNemar exact, dan latency.
8. **Grad-CAM.** Diambil dari konvolusi terakhir backbone yang resolusinya minimal 8x8.

### Final Training Configuration

| Parameter | Nilai |
|---|---|
| Tahap 1 | 15 epoch, hanya classification head yang dioptimasi |
| Tahap 2 | Maksimal 35 epoch, 2 block terakhir backbone ikut dilatih |
| Learning rate Tahap 2 | Head 0.1x learning rate terakhir Tahap 1, backbone 0.1x learning rate head |
| Classification head | Global average pooling, linear 256, ReLU, dropout, linear 2 |
| Batch size | 32 |
| Weight decay | `1e-2` |
| Scheduler | ReduceLROnPlateau, faktor 0.5, patience 5 |
| Early stopping | Patience 10, hanya di Tahap 2 |
| Bobot yang disimpan | Validation loss terendah dari kedua tahap |

Pada Tahap 1 parameter backbone dibekukan, tetapi `model.train()` tetap memperbarui statistik BatchNorm backbone.

## Setup

Butuh GPU NVIDIA dengan CUDA, karena `DEVICE` ditetapkan ke `cuda`. Versi yang dipakai saat eksperimen: Python 3.13.7, torch 2.11.0+cu128, timm 1.0.28.

Jalankan dari root project di PowerShell:

```powershell
python -m venv ml-env
.\ml-env\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` berisi library yang dipakai kedua notebook, dengan versi yang sama seperti environment eksperimen.

### Dataset

Letakkan `dataset.zip` di folder `dataset/`. Saat notebook dijalankan, sel ekstraksi mengisi folder itu menjadi:

```text
dataset/
├── dataset.zip
├── HealthySpiral/    140 citra
├── HealthyMeander/   140 citra
├── HealthyCircle/     35 citra
├── PatientSpiral/    124 citra
├── PatientMeander/   124 citra
└── PatientCircle/     31 citra
```

- `dataset.zip` harus tetap ada walaupun `dataset/` sudah diekstrak, karena sel tersebut selalu mencari file zip.
- Jika ada beberapa file `.zip` di `dataset/`, yang dipakai adalah yang pertama menurut abjad.
- Folder `dataset/` tidak ikut di git.

Internet dibutuhkan pada pemakaian pertama untuk mengunduh bobot pretrained dari timm.

## Run Guide

Pilih sesuai kebutuhan:

| Tujuan | Cara | Waktu di GTX 1650 Ti |
|---|---|---|
| Mengecek angka paper tanpa training | Option A | Sekitar 1 menit |
| Mengulang training final dan McNemar | Option B | Sekitar 30 menit |
| Mengulang semuanya, termasuk grid search | Option C | Perkiraan 3 jam atau lebih |

Waktu Option C dihitung dari kecepatan training MobileNetV4 per epoch, belum diukur langsung.

### Option A: Evaluate from Checkpoints

Butuh file `*_seed42_run1_best.pt` di `outputs_multiseed/`.

1. Buka `parkinson_final_multiseed.ipynb` dan jalankan Phase 1 sampai Phase 7.
2. Di Phase 8, jalankan hanya sel pertama, yang mendefinisikan `evaluate_by_pattern` dan `run_repeats`.
3. Tambahkan sel baru berikut sebagai pengganti sel training:

```python
runs = {}

for name in BACKBONES:
    model = build_model(name, BEST_HP["dropout"])
    model.load_state_dict(torch.load(
        Path(OUTPUT_DIR) / f"{name}_seed{SEED}_run1_best.pt",
        map_location=DEVICE,
        weights_only=True,
    ))
    rows, pooled = evaluate_by_pattern(model, name, 1)
    runs[name] = {"rows": rows, "pooled": {1: pooled}}
```

4. Lewati sel kurva training, lalu jalankan Phase 9 dan Phase 10. Nilai std akan `nan` karena hanya ada satu run.

### Option B: Final Training and McNemar Test

Buka `parkinson_final_multiseed.ipynb`, lalu Run All. Checkpoint di `outputs_multiseed/` akan ditimpa, jadi salin dulu folder itu jika bobot lama masih diperlukan.

### Option C: Full Pipeline

Salin notebook dulu agar output asli di `parkinson_final.ipynb` tidak tertimpa:

```powershell
Copy-Item parkinson_final.ipynb parkinson_paper_run.ipynb
```

Buka `parkinson_paper_run.ipynb`, lalu Run All. Checkpoint disimpan ke `outputs2/`.

Setelah itu jalankan Option B untuk mendapatkan metrik macro per pola dan McNemar. Jika hasil grid search berubah, sesuaikan `BEST_HP` di notebook tersebut.
