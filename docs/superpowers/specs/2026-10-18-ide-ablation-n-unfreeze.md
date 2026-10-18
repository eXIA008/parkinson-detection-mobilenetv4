# Ide Tambahan: Ablation Study Kedalaman Fine-Tuning (n_unfreeze)

**Status**: belum diimplementasi (ditunda) · **Sumber diskusi**: 2026-10-18
**Konteks**: ide muncul saat menimbang menambah `n_unfreeze` ke grid HP tuning `parkinson_wo_hp_tuning.ipynb`.

## Ringkasan

Alih-alih menjadikan jumlah blok backbone yang di-unfreeze (`n_unfreeze`) sebagai dimensi grid hyperparameter, jadikan **skenario/ablation terpisah** yang dijalankan **setelah** best HP final dikunci.

- Loop `n_unfreeze ∈ {0, 1, 2, 3, 4}` (5 nilai × 5 fold = ~25 run, ~1-1.5 jam) menggunakan `best_hp` tetap (lr, lr_backbone, dropout, optimizer) dari hasil `tune_grid()` MobileNetV4.
- Output: tabel + grafik perbandingan metrik val (F1/acc) per kedalaman unfreeze → tayang sebagai bagian analisis, mis. "4.x Ablation: Kedalaman Fine-Tuning".

## Alasan Skenario Terpisah (bukan masuk grid)

| | Masuk grid (4 dimensi) | Skenario terpisah |
|---|---|---|
| Runs | 675 run (135 kombinasi × 5 fold), ~15-17 jam | ~25 run, ~1-1.5 jam |
| Analisis | Efek `n_unfreeze` tercampur dengan LR/dropout di ranking — sulit diinterpretasi | Efek kedalaman unfreeze terlihat isolated pada best HP final |
| Narasi | Grid besar tapi klaim "search everything" lemah menjelaskan interaksi | Bagian ablation standar di paper ML |
| Redundansi | 9 kombinasi `n_unfreeze=0` illegal (LR backbone tidak berefek) | Tidak ada |

## Catatan Implementasi (kalau nanti dieksekusi)

1. `fit()` perlu param `n_unfreeze` (default `cfg.UNFREEZE_BLOCKS`) menggantikan akses langsung `cfg.UNFREEZE_BLOCKS`.
2. Skenario bisa berupa 1 cell setelah train_final MobileNetV4: re-run `fit()` per `n_unfreeze` pada final split (atau 5-fold ringan), `save=False`, lalu rangkum metrik.
3. Untuk `n_unfreeze=0`: catat bahwa LR backbone tidak berefek; bobot final = bobot stage 1.
4. Pertimbangkan juga mengecek fitur `unfreeze_top` untuk n > jumlah container blocks (guard).
