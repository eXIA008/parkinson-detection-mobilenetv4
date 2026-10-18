# Spec: Hyperparameter Tuning Dua Tahap (Stage 1 + Stage 2) pada `parkinson_wo_hp_tuning.ipynb`

**Tanggal**: 2026-10-18 · **Status**: Approved (rev. 2) · **File target**: `parkinson_wo_hp_tuning.ipynb` (1 file saja)

## 1. Latar Belakang

Saat ini `tune_grid()` hanya men-tuning **Stage 1** (feature extraction, backbone frozen, 10 epoch) dengan grid LR head × Optimizer × Dropout. LR backbone di Stage 2 di-hardcode `lr * 0.1` dan tidak pernah di-tuning. Setelah tuning, model dilatih ulang dengan best HP.

## 2. Goal & Non-Goals

**Goal**: Tuning mencakup seluruh pipeline 2 tahap (S1 + S2) dengan search space baru untuk LR backbone S2; best HP lengkap (termasuk `lr_backbone`) dipakai melatih ulang ketiga model final.

**Non-Goals** (tidak berubah): preprocessing, split, `run_epoch`, `train_stage`, `EarlyStopping`, `build`, protokol final training (S1 15 ep + S2 35 ep, early stop 10, ReduceLROnPlateau, AMP), evaluasi, Grad-CAM, notebook lain.

## 3. Keputusan Desain (disetujui user)

| # | Keputusan | Nilai |
|---|---|---|
| D1 | Grid LR head diubah | `(1e-2, 1e-3, 1e-4)` |
| D2 | Grid LR backbone S2 (baru) | `(1e-4, 1e-5, 1e-6)` |
| D3 | Epoch tuning | S1 = `TUNE_EPOCHS` 10, S2 = `TUNE_STAGE2_EPOCHS` 15 |
| D4 | Struktur tuning | Full grid: S1+S2 berurutan per kombinasi (bukan sequential best-of-S1) |
| D5 | Best HP dipakai semua model | Ya, MobileNetV2 & EfficientNetV2-S juga terima `lr_backbone` hasil tuning |
| D6 | Ranking | Mean val F1 5 fold → tie-break val acc mean (tetap) |
| D7 | Early stopping saat tuning | Tidak (konsisten dengan perilaku lama) |

## 4. Perubahan Teknis

### 4.1 Cell CFG (id `3436ed93`)
```python
GRID_LR: tuple = (1e-2, 1e-3, 1e-4)             # diubah
GRID_LR_BACKBONE: tuple = (1e-4, 1e-5, 1e-6)    # baru
TUNE_STAGE2_EPOCHS: int = 15                     # baru
```

### 4.2 `fit()` (cell id `f73821a4-…`)
Signature baru:
```python
def fit(model, name, tag, train_loader, val_loader, lr,
        lr_backbone=None, stage1_epochs=None, stage2_epochs=None,
        stage2=True, optimizer="adam", early_stop=True, save=True):
```
- `lr_backbone=None` → default `lr * 0.1` (backward compatible)
- `stage1_epochs/stage2_epochs=None` → default `cfg.STAGE1_EPOCHS / cfg.STAGE2_EPOCHS`
- `stopper` hanya dibuat jika `early_stop=True`; saat tuning (`early_stop=False`) S2 tetap berjalan → gate menjadi `if stage2 and (stopper is None or not stopper.stop)`
- Parameter group backbone di optimizer S2 memakai `lr_backbone` (tidak lagi hardcode `lr * 0.1`)
- `torch.save` hanya jika `save=True` (final training saja)
- Logika "stage 2 tidak mengalahkan stage 1" tetap, hanya relevan saat `early_stop=True`

### 4.3 `tune_grid()` (cell yang sama)
- Loop 4 dimensi: LR head × Optimizer {adam, sgd} × Dropout {0.3, 0.4, 0.5} × LR backbone = **54 kombinasi × 5 fold = 270 run**
- Per run: `fit(..., lr=lr, lr_backbone=lr_bb, stage1_epochs=cfg.TUNE_EPOCHS, stage2_epochs=cfg.TUNE_STAGE2_EPOCHS, optimizer=opt_name, early_stop=False, save=False)`
- Skor: `predict()` pada state epoch terakhir setelah S2 (konsisten perilaku lama — tanpa best-state tracking saat tuning)
- Tabel grid menambah kolom `lr_backbone`; sort tetap `val_f1_mean` → `val_acc_mean`
- `best_hp` = `{optimizer, lr, dropout, lr_backbone}`

### 4.4 `train_final()` + 3 cell pemanggil
```python
def train_final(name, lr, dropout=None, optimizer="adam", lr_backbone=None):
```
Meneruskan `lr_backbone` ke `fit()` (final: `early_stop=True, save=True` secara default). Ketiga cell pemanggil (MobileNetV4, MobileNetV2, EfficientNetV2-S) berubah ke keyword args + `lr_backbone=best_hp["lr_backbone"]`.

### 4.5 Markdown (2 cell)
- Header tabel (id `97747769`), baris tahap 7: grid 4 dimensi, tuning S1+S2
- TAHAP 4 (id `882ec5c8`): "tahap 1 saja, 15 epoch penuh" → "S1 10 ep + S2 15 ep, tanpa early stopping; tahap 2 memakai LR backbone hasil tuning"

## 5. Edge Cases

- **LR head 1e-2 + AdamW berpotensi divergen** — diterima; skor fold akan otomatis rendah dan tereliminasi oleh ranking. Bagian dari eksplorasi grid yang diinginkan.
- **SGD + LR kecil tidak konvergen dalam 10 epoch** — sudah terjadi pada run lama (va_acc ~0.5), tidak berubah.
- **VRAM**: konfigurasi tuning S2 identik dengan final training (2 blok unfrozen + AMP bf16) yang sudah terbukti muat 4 GB.
- **`assert STAGE1_EPOCHS + STAGE2_EPOCHS == EPOCHS`** tetap berlaku (hanya mengikat protokol final training).

## 6. Verifikasi (tanpa menjalankan training)

1. `json.load` notebook → JSON valid
2. `ast.parse` pada source setiap code cell yang diubah → sintaks Python valid
3. Skrip verifikasi bersifat sementara dan dihapus setelah lulus
4. **Run penuh tidak dieksekusi agen** (estimasi ~7 jam GPU): user me-re-run notebook sendiri; output lama terganti saat re-run

## 7. Estimasi Dampak

- Tuning: 270 run × 25 ep ≈ 6.750 epoch ≈ 7 jam (S1 ~3 s/ep frozen; S2 ~4.3 s/ep unfrozen, per log sebelumnya)
- Final training & evaluasi: tidak berubah
