# Design: HP Tuning dengan SGKF + Retrain Single-Model

Notebook: `parkinson_wo_hp_tuning.ipynb`
Tanggal: 2026-09-30

## Tujuan

Mengubah metodologi notebook dari:

- **Lama:** 5-fold SGKF per pola → 5 model → prediksi test = rata-rata probabilitas (ensemble soft voting), HP fixed.

menjadi:

- **Baru:** 5-fold SGKF dipakai untuk **grid search hyperparameter** → HP terbaik → **retrain 1 model** pada seluruh 80% train (dengan val internal kecil untuk early stopping) → prediksi test dari **1 model** (bukan ensemble).

## Keputusan yang disetujui user

| Keputusan | Pilihan |
|---|---|
| Metode pencarian | Grid search manual (tanpa library tambahan) |
| HP yang di-tune | LR ∈ {1e-4, 3e-4, 1e-3} × Dropout ∈ {0.3, 0.5} → 6 kandidat |
| Skor pemilihan | Mean val_loss antar 5 fold |
| Level grid | **Satu grid global per arsitektur** (seragam untuk ketiga pola) |
| Strategi retrain | Retrain full train set, sisihkan ~15% train sebagai val internal (subject-wise, stratified) untuk early stopping + ReduceLROnPlateau |
| Biaya tuning | Tuning ringkas: Tahap 1 = 8 epoch, Tahap 2 = 17 epoch (total 25, early stopping tetap aktif); retrain final = protocol penuh 50 epoch |

## Alur Baru

```
Holdout 80:20 subject-wise (tidak berubah)
   │
   ▼  Grid Search HP (per arsitektur)
6 kandidat (LR × Dropout)
   × 3 pola × 5-fold SGKF (group = subject_id)
   → skor kandidat = mean val_loss dari 15 run (3 pola × 5 fold)
   → pilih 1 HP terbaik per arsitektur
   │
   ▼  Retrain Final (per arsitektur × pola = 3 model per arsitektur)
Seluruh 80% train dikurangi val internal ~15% (subject-wise stratified
per pola; circle group berukuran 1 → setara stratified split)
   → protocol penuh: Tahap 1 = 15 epoch frozen, Tahap 2 = 35 epoch
     fine-tune, early stopping patience 10 (val_loss), ReduceLROnPlateau
   → HP terbaik (LR, Dropout) dipakai
   │
   ▼  Evaluasi Test (20% holdout, tetap)
Prediksi dari 1 model final per pola → metrik + confusion matrix + ROC
```

## Perubahan Konkret di Notebook

### 1. CFG (cell 4)
Tambah field:
```python
GRID: tuple = ((1e-4, 0.3), (1e-4, 0.5), (3e-4, 0.3), (3e-4, 0.5), (1e-3, 0.3), (1e-3, 0.5))
TUNE_STAGE1_EPOCHS: int = 8
TUNE_STAGE2_EPOCHS: int = 17
FINAL_VAL_RATIO: float = 0.15
```

### 2. `build()` (cell 22)
Terima parameter `dropout: float = cfg.DROPOUT`, diteruskan ke `ParkinsonNet` (head dropout). Default tetap dari CFG agar pemanggilan lama tidak rusak.

### 3. `fit()` (cell 25)
Tambah parameter: `lr: float = cfg.LR`, `stage1_epochs: int = cfg.STAGE1_EPOCHS`, `stage2_epochs: int = cfg.STAGE2_EPOCHS`, `save_path: str | None = None`.
- Tuning memanggil `fit` dengan epoch ringkas dan `save_path=None` (tidak menulis .pt).
- Retrain final memanggil `fit` dengan protocol penuh + path simpan.
- Kembalikan juga `best_val_loss` (dari `stopper.best`) untuk skor tuning.

### 4. Cell baru: Grid Search (setelah cell 25, sebelum evaluasi)
```python
def tune(name: str) -> pd.DataFrame:
    """Grid search per arsitektur: untuk tiap kandidat (lr, dropout),
    jalankan 5-fold SGKF di ketiga pola (epoch ringkas), skor = mean val_loss.
    Return tabel ringkasan + set cfg terbaik via atribut .best."""
```
- Loop: `for lr, drop in cfg.GRID` → `for pat in PATTERN_NAMES` → `for f in make_folds(...)`.
- `set_seed(SEED)` sebelum tiap run agar perbandingan adil.
- Skor kandidat = mean val_loss semua (pola, fold); tabel `kandidat × (mean_val_loss, std, per-pola)` ditampilkan untuk dilaporkan.
- Terbaik = `idxmin` mean_val_loss.
- **Tidak ada bobot yang disimpan saat tuning.**

### 5. Cell baru: Split final (val internal)
```python
def make_final_split(train_pat_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """~85:15 subject-wise stratified: StratifiedGroupKFold(n_splits=7,
    shuffle=True, random_state=SPLIT_SEED), ambil fold pertama sebagai val.
    Reuse mesin make_folds; circle (group berukuran 1) setara stratified."""
```

### 6. Cell baru: Retrain + Evaluasi single model
```python
def run_single(name: str, pattern: str, best_lr: float, best_drop: float):
    """Split final → latih 1 model (protocol penuh, HP terbaik) di
    train-final → prediksi test → dict{model, hist, test_df, y_proba}."""
```
- Simpan bobot: `outputs/<nama>_<pola>_best.pt` (satu file per pola, menggantikan `..._fold<k>_best.pt`).
- `eval_pattern` diadaptasi: input `y_proba` langsung dari 1 model (menggantikan `y_proba_ens`); tampilan metrik/confusion/ROC tidak berubah.

### 7. Cell eksekusi (32, 34, 36, 38–40)
```python
set_seed(SEED)
tune_df = tune("MobileNetV4")            # tampil tabel + HP terbaik
best_lr, best_drop = tune_df.best
cv_results["MobileNetV4"] = {pat: run_single("MobileNetV4", pat, best_lr, best_drop) for pat in PATTERN_NAMES}
```
- Histories dari retrain final (bukan dari fold tuning).
- Seluruh sel per arsitektur (MobileNetV4, MobileNetV2, EfficientNetV2-S) pola eksekusinya identik.

### 8. Markdown (cell 1 judul, 7, 19, 24, 28+)
Diperbarui:
- Cell 7 & 19: metodologi → "SGKF untuk HP tuning → retrain full-train dengan val internal → 1 model per pola".
- Cell 24: hapus klaim "hyperparameter identik tanpa tuning", ganti penjelasan grid search + protocol ringkas untuk tuning vs penuh untuk final.
- Nama file bobot & jumlah model diperbarui.

## Biaya

- Tuning: 6 kandidat × 3 pola × 5 fold = 90 run ringkas per arsitektur; × 3 arsitektur = **270 run ringkas** (max 25 epoch, early stopping biasanya lebih cepat).
- Retrain: 3 pola × 3 arsitektur = **9 run penuh** (50 epoch max).
- Perkiraan total ≈ 3–4× waktu training pipeline lama.

## Yang TIDAK Berubah

Preprocessing (BlueTrace, resize, normalisasi), augmentasi on-the-fly, arsitektur backbone & head, skema 2-tahap training, early stopping (val_loss, patience 10), ReduceLROnPlateau, seed, holdout test set 20% subject-wise, loss BCE, batch 32.

## Out of Scope

- Optuna/random search, tuning per pola, tuning batch size/weight decay/optimizer, ensemble hybrid, TTA.
