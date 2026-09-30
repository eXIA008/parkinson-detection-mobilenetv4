# HP Tuning via SGKF + Retrain Single-Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ubah `parkinson_wo_hp_tuning.ipynb` dari ensemble 5-fold (HP fixed) menjadi: grid search HP via 5-fold SGKF → retrain 1 model pada seluruh train dengan HP terbaik → prediksi test dari 1 model.

**Architecture:** Semua perubahan di dalam notebook itu sendiri (bukan file .py terpisah). Fungsi training existing (`fit`, `make_folds`, `eval_pattern`) diparameterisasi; ditambah 3 fungsi baru (`tune`, `make_final_split`, `run_single`). Karena notebook tidak bisa di-unit-test dengan pytest, setiap task diverifikasi dengan script smoke-test sementara di `C:\Users\daisa\AppData\Local\Temp\opencode` yang mengeksekusi fungsi notebook terhadap dataframe sintetis kecil (CPU, batch kecil), lalu dihapus.

**Tech Stack:** Python 3.13, PyTorch 2.11 (CUDA), timm 1.0.28, scikit-learn, pandas — semuanya sudah ada di `.\ml-env\Scripts\python.exe`. Notebook diedit via script Python (`nbformat` atau manipulasi `json` langsung dengan `python -X utf8`).

## Global Constraints

- Notebook target: `C:\Users\daisa\Desktop\Isaaq Vault\My Project\parkinson\parkinson_wo_hp_tuning.ipynb` (48 cells, indeks 0–47).
- Python interpreter untuk semua verifikasi: `.\ml-env\Scripts\python.exe` (system python TIDAK punya torch).
- Selalu jalankan python dengan `-X utf8` (Windows cp1252 akan crash pada karakter →/± di markdown).
- Edit notebook via script python (json), bukan edit manual — file .ipynb berisi blob base64 output besar.
- HP grid FINAL (verbatim dari spec): `GRID = ((1e-4, 0.3), (1e-4, 0.5), (3e-4, 0.3), (3e-4, 0.5), (1e-3, 0.3), (1e-3, 0.5))`; `TUNE_STAGE1_EPOCHS = 8`; `TUNE_STAGE2_EPOCHS = 17`; `FINAL_VAL_RATIO = 0.15`.
- Skor tuning = mean val_loss antar fold & pola; terbaik = argmin; satu grid global per arsitektur (seragam untuk 3 pola).
- Protocol tuning ringkas: Tahap 1 = 8 epoch, Tahap 2 = 17 epoch, early stopping patience tetap 10. Retrain final: protocol penuh 15+35=50 epoch.
- Val internal retrain final: ~15% train, subject-wise stratified, `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=cfg.SPLIT_SEED)`, ambil fold pertama sebagai val.
- Tidak ada bobot .pt yang disimpan selama tuning; bobot final disimpan sebagai `outputs2/<nama>_<pola>_best.pt` (OUTPUT_DIR existing = `./outputs2`).
- Jangan jalankan notebook penuh (butuh dataset & GPU berjam-jam). Verifikasi hanya smoke-test fungsi dengan data sintetis.
- Struktur dict `results` TIDAK berubah (tetap `{model: {pola: (y_true, y_pred, y_proba)}}`) agar cell perbandingan (42) tidak tersentuh.
- Buat backup notebook sebelum edit pertama: `Copy-Item parkinson_wo_hp_tuning.ipynb parkinson_wo_hp_tuning.ipynb.bak`.

---

### Task 1: CFG baru + backup notebook

**Files:**
- Modify: `parkinson_wo_hp_tuning.ipynb` cell 4 (CFG dataclass)
- Create: `parkinson_wo_hp_tuning.ipynb.bak` (backup, satu kali)

**Interfaces:**
- Produces: field CFG baru yang dipakai semua task berikutnya: `cfg.GRID: tuple`, `cfg.TUNE_STAGE1_EPOCHS: int`, `cfg.TUNE_STAGE2_EPOCHS: int`, `cfg.FINAL_VAL_RATIO: float`.

- [ ] **Step 1: Backup notebook**

```powershell
Copy-Item "parkinson_wo_hp_tuning.ipynb" "parkinson_wo_hp_tuning.ipynb.bak"
```

- [ ] **Step 2: Edit cell 4 via script json**

Tulis `C:\Users\daisa\AppData\Local\Temp\opencode\edit_cfg.py`:

```python
import json

NB = r"C:\Users\daisa\Desktop\Isaaq Vault\My Project\parkinson\parkinson_wo_hp_tuning.ipynb"
nb = json.load(open(NB, encoding="utf-8"))

src = "".join(nb["cells"][4]["source"])
old = """    EARLY_STOP_PATIENCE: int = 10
"""
new = """    EARLY_STOP_PATIENCE: int = 10

    # Grid search HP (StratifiedGroupKFold): kandidat (lr, dropout)
    GRID: tuple = ((1e-4, 0.3), (1e-4, 0.5), (3e-4, 0.3), (3e-4, 0.5), (1e-3, 0.3), (1e-3, 0.5))
    TUNE_STAGE1_EPOCHS: int = 8                   # tuning ringkas: tahap 1
    TUNE_STAGE2_EPOCHS: int = 17                  # tuning ringkas: tahap 2 (total 25)
    FINAL_VAL_RATIO: float = 0.15                 # val internal utk retrain final (~85:15)
"""
assert old in src, "anchor EARLY_STOP_PATIENCE tidak ditemukan di cell 4"
nb["cells"][4]["source"] = (src.replace(old, new)).splitlines(keepends=True)
json.dump(nb, open(NB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("cell 4 OK")
```

Jalankan:

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 "C:\Users\daisa\AppData\Local\Temp\opencode\edit_cfg.py"
```

Expected: `cell 4 OK`

- [ ] **Step 3: Verifikasi CFG**

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 -c "
import json
nb = json.load(open(r'parkinson_wo_hp_tuning.ipynb', encoding='utf-8'))
src = ''.join(nb['cells'][4]['source'])
for tok in ['GRID: tuple', 'TUNE_STAGE1_EPOCHS: int = 8', 'TUNE_STAGE2_EPOCHS: int = 17', 'FINAL_VAL_RATIO: float = 0.15']:
    assert tok in src, tok
print('CFG OK')
"
```

Expected: `CFG OK`

- [ ] **Step 4: Commit**

```powershell
rtk git add parkinson_wo_hp_tuning.ipynb
rtk git commit -m "feat(notebook): tambah config grid search HP (GRID, tuning epochs, val ratio)"
```

---

### Task 2: Parameterisasi `build()` dan `fit()`

**Files:**
- Modify: `parkinson_wo_hp_tuning.ipynb` cell 22 (`build`) dan cell 25 (`fit`)

**Interfaces:**
- Consumes: `cfg.GRID`, `cfg.TUNE_STAGE1_EPOCHS`, `cfg.TUNE_STAGE2_EPOCHS` (Task 1).
- Produces:
  - `build(name: str, dropout: float = None) -> ParkinsonNet` (dropout None → `cfg.DROPOUT`)
  - `fit(model, name, pattern, fold, train_loader, val_loader, lr=None, stage1_epochs=None, stage2_epochs=None, save_path=None) -> history dict` (None → nilai cfg; save_path None → tidak menyimpan .pt; history kini juga berisi `best_val_loss`).

- [ ] **Step 1: Edit cell 22 (`build`)**

Tulis `C:\Users\daisa\AppData\Local\Temp\opencode\edit_build.py`:

```python
import json

NB = r"C:\Users\daisa\Desktop\Isaaq Vault\My Project\parkinson\parkinson_wo_hp_tuning.ipynb"
nb = json.load(open(NB, encoding="utf-8"))

src = "".join(nb["cells"][22]["source"])
old = '''def build(name: str) -> ParkinsonNet:
    m = ParkinsonNet(cfg.BACKBONES[name], cfg).to(DEVICE)
'''
new = '''def build(name: str, dropout: float = None) -> ParkinsonNet:
    if dropout is None:
        dropout = cfg.DROPOUT
    m = ParkinsonNet(cfg.BACKBONES[name], cfg, dropout=dropout).to(DEVICE)
'''
assert old in src, "anchor build tidak ditemukan"
src = src.replace(old, new)

old_cls = '''    def __init__(self, backbone_name: str, cfg: CFG):
'''
new_cls = '''    def __init__(self, backbone_name: str, cfg: CFG, dropout: float = None):
'''
assert old_cls in src, "anchor __init__ tidak ditemukan"
src = src.replace(old_cls, new_cls)

old_head = '''        self.head = nn.Sequential(
            nn.Linear(feat_dim, cfg.HEAD_UNITS),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.DROPOUT),
'''
new_head = '''        self.head = nn.Sequential(
            nn.Linear(feat_dim, cfg.HEAD_UNITS),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout if dropout is not None else cfg.DROPOUT),
'''
assert old_head in src, "anchor head tidak ditemukan"
src = src.replace(old_head, new_head)

nb["cells"][22]["source"] = src.splitlines(keepends=True)
json.dump(nb, open(NB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("cell 22 OK")
```

Jalankan:

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 "C:\Users\daisa\AppData\Local\Temp\opencode\edit_build.py"
```

Expected: `cell 22 OK`

- [ ] **Step 2: Edit cell 25 (`fit`)**

Tulis `C:\Users\daisa\AppData\Local\Temp\opencode\edit_fit.py`:

```python
import json

NB = r"C:\Users\daisa\Desktop\Isaaq Vault\My Project\parkinson\parkinson_wo_hp_tuning.ipynb"
nb = json.load(open(NB, encoding="utf-8"))

src = "".join(nb["cells"][25]["source"])

old_sig = '''def fit(model, name: str, pattern: str, fold: int, train_loader, val_loader):
    criterion = nn.BCELoss()
    scaler = torch.amp.GradScaler(enabled=(DEVICE.type == "cuda"))
    stopper = EarlyStopping(cfg.EARLY_STOP_PATIENCE)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    # Tahap 1: feature extraction (backbone frozen)
    model.freeze()
    opt1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.LR, betas=cfg.ADAM_BETAS)
    train_stage(model, train_loader, val_loader, criterion, opt1, scaler,
                f"[{name}|{pattern}|f{fold}] Tahap 1", cfg.STAGE1_EPOCHS, stopper, history)

    # Tahap 2: fine-tuning (buka blok teratas, lr lebih rendah utk backbone)
    if not stopper.stop:
        model.unfreeze_top(cfg.UNFREEZE_BLOCKS)
        stopper.reset_counter()
        opt2 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                                 lr=cfg.LR * 0.1, betas=cfg.ADAM_BETAS)
        train_stage(model, train_loader, val_loader, criterion, opt2, scaler,
                    f"[{name}|{pattern}|f{fold}] Tahap 2", cfg.STAGE2_EPOCHS, stopper, history)

    model.load_state_dict(stopper.best_state)
    torch.save(model.state_dict(), Path(cfg.OUTPUT_DIR) / f"{name}_{pattern}_fold{fold}_best.pt")
    return history
'''
new_sig = '''def fit(model, name: str, pattern: str, fold: int, train_loader, val_loader,
        lr: float = None, stage1_epochs: int = None, stage2_epochs: int = None,
        save_path=None):
    lr = cfg.LR if lr is None else lr
    stage1_epochs = cfg.STAGE1_EPOCHS if stage1_epochs is None else stage1_epochs
    stage2_epochs = cfg.STAGE2_EPOCHS if stage2_epochs is None else stage2_epochs
    criterion = nn.BCELoss()
    scaler = torch.amp.GradScaler(enabled=(DEVICE.type == "cuda"))
    stopper = EarlyStopping(cfg.EARLY_STOP_PATIENCE)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    # Tahap 1: feature extraction (backbone frozen)
    model.freeze()
    opt1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, betas=cfg.ADAM_BETAS)
    train_stage(model, train_loader, val_loader, criterion, opt1, scaler,
                f"[{name}|{pattern}|f{fold}] Tahap 1", stage1_epochs, stopper, history)

    # Tahap 2: fine-tuning (buka blok teratas, lr lebih rendah utk backbone)
    if not stopper.stop:
        model.unfreeze_top(cfg.UNFREEZE_BLOCKS)
        stopper.reset_counter()
        opt2 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                                 lr=lr * 0.1, betas=cfg.ADAM_BETAS)
        train_stage(model, train_loader, val_loader, criterion, opt2, scaler,
                    f"[{name}|{pattern}|f{fold}] Tahap 2", stage2_epochs, stopper, history)

    model.load_state_dict(stopper.best_state)
    history["best_val_loss"] = stopper.best
    if save_path is not None:
        torch.save(model.state_dict(), save_path)
    return history
'''
assert old_sig in src, "anchor fit tidak ditemukan"
src = src.replace(old_sig, new_sig)

nb["cells"][25]["source"] = src.splitlines(keepends=True)
json.dump(nb, open(NB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("cell 25 OK")
```

Jalankan:

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 "C:\Users\daisa\AppData\Local\Temp\opencode\edit_fit.py"
```

Expected: `cell 25 OK`

- [ ] **Step 3: Verifikasi parameterisasi**

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 -c "
import json
nb = json.load(open(r'parkinson_wo_hp_tuning.ipynb', encoding='utf-8'))
s22 = ''.join(nb['cells'][22]['source']); s25 = ''.join(nb['cells'][25]['source'])
assert 'def build(name: str, dropout: float = None)' in s22
assert 'def __init__(self, backbone_name: str, cfg: CFG, dropout: float = None)' in s22
assert 'def fit(model, name: str, pattern: str, fold: int, train_loader, val_loader,' in s25
assert 'lr: float = None' in s25 and 'save_path=None' in s25
assert 'history[\"best_val_loss\"] = stopper.best' in s25
assert 'fold{fold}_best.pt' not in s25
print('param OK')
"
```

Expected: `param OK`

- [ ] **Step 4: Commit**

```powershell
rtk git add parkinson_wo_hp_tuning.ipynb
rtk git commit -m "feat(notebook): parameterisasi build(dropout) dan fit(lr, epochs, save_path)"
```

---

### Task 3: Fungsi tuning, split final, retrain single, eval_pattern

**Files:**
- Modify: `parkinson_wo_hp_tuning.ipynb` cell 27 (`run_cv` → `run_single`, `eval_pattern`)
- Create (insert sebagai cell baru setelah cell 25): cell `tune` + `make_final_split`

**Interfaces:**
- Consumes: `build(name, dropout)`, `fit(..., lr, stage1_epochs, stage2_epochs, save_path)`, `make_folds`, `make_fold_loaders`, `predict`, `eval_transform`, `NewHandPDDataset`, `cfg.FINAL_VAL_RATIO`, `cfg.TUNE_*` (Task 1–2).
- Produces:
  - `tune(name: str) -> pd.DataFrame` dengan atribut `.best = (lr, dropout)` dan kolom `["lr", "dropout", "mean_val_loss", "std_val_loss", "spiral", "meander", "circle"]`.
  - `make_final_split(train_pat_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]` (train_part, val_part, subject-wise ~85:15).
  - `run_single(name: str, pattern: str, best_lr: float, best_drop: float) -> dict` dengan keys `{"model", "hist", "test_df", "y_proba"}`.
  - `eval_pattern(name, pattern, cv)` TIDAK berubah signature; sekarang menerima dict berisi `y_proba` (bukan `y_proba_ens`).

- [ ] **Step 1: Insert cell baru setelah cell 25 (tune + make_final_split)**

Tulis `C:\Users\daisa\AppData\Local\Temp\opencode\insert_tune.py`:

```python
import json

NB = r"C:\Users\daisa\Desktop\Isaaq Vault\My Project\parkinson\parkinson_wo_hp_tuning.ipynb"
nb = json.load(open(NB, encoding="utf-8"))

TUNE_SRC = '''### Grid Search Hyperparameter (SGKF) + Split Final untuk Retrain

`make_folds` tetap dipakai, tetapi kini untuk **grid search HP**: tiap kandidat (lr, dropout) dievaluasi dengan 5-fold SGKF pada ketiga pola (protocol ringkas, Tahap 1 = 8 epoch + Tahap 2 = 17 epoch, early stopping tetap aktif). Skor kandidat = **mean val_loss** antar semua (pola, fold). Satu grid global per arsitektur → 1 HP terbaik dipakai untuk ketiga pola.

Setelah HP terbaik didapat, `make_final_split` menyisihkan ~15% data latih (subject-wise stratified) sebagai val internal untuk early stopping & ReduceLROnPlateau pada retrain final di seluruh sisa data latih.'''

TUNE_CODE = '''def tune(name: str) -> pd.DataFrame:
    """Grid search per arsitektur: tiap kandidat (lr, dropout) dievaluasi
    5-fold SGKF di ketiga pola (epoch ringkas). Skor = mean val_loss.
    Return DataFrame ringkasan dgn atribut .best = (lr, dropout)."""
    rows = []
    for lr, drop in cfg.GRID:
        losses = {pat: [] for pat in PATTERN_NAMES}
        for pat in PATTERN_NAMES:
            tr_pat = train_df[train_df.pattern == pat].reset_index(drop=True)
            for f in make_folds(tr_pat, cfg):
                train_loader, val_loader = make_fold_loaders(f)
                set_seed(SEED)
                model = build(name, dropout=drop)
                h = fit(model, name, pat, f["fold"], train_loader, val_loader,
                        lr=lr, stage1_epochs=cfg.TUNE_STAGE1_EPOCHS,
                        stage2_epochs=cfg.TUNE_STAGE2_EPOCHS, save_path=None)
                losses[pat].append(h["best_val_loss"])
        mean_all = np.mean([v for pat in PATTERN_NAMES for v in losses[pat]])
        rows.append({"lr": lr, "dropout": drop, "mean_val_loss": mean_all,
                     "std_val_loss": np.std([v for pat in PATTERN_NAMES for v in losses[pat]]),
                     **{pat: np.mean(losses[pat]) for pat in PATTERN_NAMES}})
        print(f"[tune {name}] lr={lr} dropout={drop} -> mean_val_loss={mean_all:.4f}")
    df = pd.DataFrame(rows)
    best = df.loc[df.mean_val_loss.idxmin()]
    df.best = (float(best.lr), float(best.dropout))
    print(f"HP terbaik {name}: lr={best.lr}, dropout={best.dropout} "
          f"(mean_val_loss={best.mean_val_loss:.4f})")
    return df


def make_final_split(train_pat_df: pd.DataFrame):
    """~85:15 subject-wise stratified utk retrain final:
    StratifiedGroupKFold n=7, fold pertama = val internal."""
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=cfg.SPLIT_SEED)
    tr_idx, va_idx = next(sgkf.split(train_pat_df, train_pat_df["label"],
                                     groups=train_pat_df["subject_id"]))
    return (train_pat_df.iloc[tr_idx].reset_index(drop=True),
            train_pat_df.iloc[va_idx].reset_index(drop=True))'''

cells = nb["cells"]
md = {"cell_type": "markdown", "metadata": {}, "source": TUNE_SRC.splitlines(keepends=True)}
code = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
        "source": TUNE_CODE.splitlines(keepends=True)}
cells[26:26] = [md, code]
json.dump(nb, open(NB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("insert OK, total cells:", len(cells))
```

Jalankan:

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 "C:\Users\daisa\AppData\Local\Temp\opencode\insert_tune.py"
```

Expected: `insert OK, total cells: 50`

- [ ] **Step 2: Ganti `run_cv` → `run_single` dan adaptasi `eval_pattern` (cell index KINI 29)**

Setelah insert, cell 27 lama bergeser +2 → index 29. Tulis `C:\Users\daisa\AppData\Local\Temp\opencode\edit_run.py`:

```python
import json

NB = r"C:\Users\daisa\Desktop\Isaaq Vault\My Project\parkinson\parkinson_wo_hp_tuning.ipynb"
nb = json.load(open(NB, encoding="utf-8"))

src = "".join(nb["cells"][29]["source"])

old_run = '''def run_cv(name: str, pattern: str):
    """5-fold CV utk satu arsitektur & satu pola: latih per fold, kumpulkan
    model & proba ensemble utk test set. Return dict{fold_models, hist, test_df, y_proba_ens}."""
    tr_pat = train_df[train_df.pattern == pattern].reset_index(drop=True)
    te_pat = test_df[test_df.pattern == pattern].reset_index(drop=True)
    fold_models, hists, ens = {}, {}, np.zeros(len(te_pat))
    for f in make_folds(tr_pat, cfg):
        k = f["fold"]
        print(f"\\n===== {name} | {pattern} | fold {k}/{cfg.N_FOLDS} =====")
        train_loader, val_loader = make_fold_loaders(f)
        set_seed(SEED)
        model = build(name)
        hists[k] = fit(model, name, pattern, k, train_loader, val_loader)
        fold_models[k] = model
        _, _, p_test = predict(model, DataLoader(NewHandPDDataset(te_pat, eval_transform),
                                                 batch_size=cfg.BATCH_SIZE, shuffle=False,
                                                 num_workers=cfg.NUM_WORKERS, pin_memory=True))
        ens += p_test / cfg.N_FOLDS
    return {"fold_models": fold_models, "histories": hists,
            "test_df": te_pat, "y_proba_ens": ens}
'''
new_run = '''def run_single(name: str, pattern: str, best_lr: float, best_drop: float):
    """Retrain 1 model di seluruh data latih (dikurangi val internal ~15%)
    dgn HP terbaik, protocol penuh; prediksi test dari model tunggal.
    Return dict{model, hist, test_df, y_proba}."""
    tr_pat = train_df[train_df.pattern == pattern].reset_index(drop=True)
    te_pat = test_df[test_df.pattern == pattern].reset_index(drop=True)
    tr_part, va_part = make_final_split(tr_pat)
    print(f"===== {name} | {pattern} | retrain final: "
          f"train={len(tr_part)}, val_internal={len(va_part)}, "
          f"lr={best_lr}, dropout={best_drop} =====")
    train_loader = DataLoader(NewHandPDDataset(tr_part, train_transform), batch_size=cfg.BATCH_SIZE,
                              shuffle=True, num_workers=cfg.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(NewHandPDDataset(va_part, eval_transform), batch_size=cfg.BATCH_SIZE,
                            shuffle=False, num_workers=cfg.NUM_WORKERS, pin_memory=True)
    set_seed(SEED)
    model = build(name, dropout=best_drop)
    hist = fit(model, name, pattern, 0, train_loader, val_loader, lr=best_lr,
               save_path=Path(cfg.OUTPUT_DIR) / f"{name}_{pattern}_best.pt")
    _, _, y_proba = predict(model, DataLoader(NewHandPDDataset(te_pat, eval_transform),
                                              batch_size=cfg.BATCH_SIZE, shuffle=False,
                                              num_workers=cfg.NUM_WORKERS, pin_memory=True))
    return {"model": model, "hist": hist, "test_df": te_pat, "y_proba": y_proba}
'''
assert old_run in src, "anchor run_cv tidak ditemukan"
src = src.replace(old_run, new_run)

old_doc = '''    """Ensemble proba 5 fold -> metrik + confusion + ROC utk satu pola."""
    te_pat = cv["test_df"]
    y_proba = cv["y_proba_ens"]
'''
new_doc = '''    """Proba model tunggal -> metrik + confusion + ROC utk satu pola."""
    te_pat = cv["test_df"]
    y_proba = cv["y_proba"]
'''
assert old_doc in src, "anchor eval_pattern tidak ditemukan"
src = src.replace(old_doc, new_doc)

nb["cells"][29]["source"] = src.splitlines(keepends=True)
json.dump(nb, open(NB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("cell 29 OK")
```

Jalankan:

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 "C:\Users\daisa\AppData\Local\Temp\opencode\edit_run.py"
```

Expected: `cell 29 OK`

- [ ] **Step 3: Verifikasi Task 3**

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 -c "
import json
nb = json.load(open(r'parkinson_wo_hp_tuning.ipynb', encoding='utf-8'))
assert len(nb['cells']) == 50
srcs = [''.join(c['source']) for c in nb['cells']]
assert any('def tune(name: str)' in s for s in srcs)
assert any('def make_final_split' in s for s in srcs)
s29 = srcs[29]
assert 'def run_single(name: str, pattern: str, best_lr: float, best_drop: float)' in s29
assert 'run_cv' not in s29
assert 'y_proba_ens' not in ''.join(srcs)
assert 'def eval_pattern' in s29
print('Task3 OK')
"
```

Expected: `Task3 OK`

- [ ] **Step 4: Commit**

```powershell
rtk git add parkinson_wo_hp_tuning.ipynb
rtk git commit -m "feat(notebook): tune() grid search SGKF, make_final_split, run_single replacing run_cv"
```

---

### Task 4: Cell eksekusi per arsitektur + kurva loss + benchmark + Grad-CAM

**Files:**
- Modify: `parkinson_wo_hp_tuning.ipynb` cell 35 (MobileNetV4 exec), 36 (kurva), 38 (MobileNetV2 exec), 39 (kurva), 41 (EfficientNetV2-S exec), 42 (kurva), 25 (`bench_table` — index tetap 25, `benchmark_table`), 48 (Grad-CAM)

Semua index sudah bergeser +2 dari kondisi awal (Task 3 menyisipkan 2 cell di posisi 26).

**Interfaces:**
- Consumes: `tune(name) -> df.best`, `run_single(name, pattern, best_lr, best_drop) -> {"model", "hist", "test_df", "y_proba"}`, `eval_pattern`, `make_final_split` (Task 3).
- Produces: dict global `tune_results`, `trained_models` kini `{model: {pola: model}}` (bukan `{pola: {fold: model}}`), `histories` kini `{model: {pola: hist}}`.

- [ ] **Step 1: Edit cell 35 (MobileNetV4 exec)**

Tulis `C:\Users\daisa\AppData\Local\Temp\opencode\edit_exec.py`:

```python
import json

NB = r"C:\Users\daisa\Desktop\Isaaq Vault\My Project\parkinson\parkinson_wo_hp_tuning.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
cells = nb["cells"]

def set_src(idx, text):
    cells[idx]["source"] = text.splitlines(keepends=True)

set_src(35, '''set_seed(SEED)
tune_results["MobileNetV4"] = tune("MobileNetV4")
display(tune_results["MobileNetV4"].round(4))
best_lr, best_drop = tune_results["MobileNetV4"].best
cv_results["MobileNetV4"] = {pat: run_single("MobileNetV4", pat, best_lr, best_drop) for pat in PATTERN_NAMES}
trained_models["MobileNetV4"] = {pat: cv_results["MobileNetV4"][pat]["model"] for pat in PATTERN_NAMES}
histories["MobileNetV4"] = {pat: cv_results["MobileNetV4"][pat]["hist"] for pat in PATTERN_NAMES}
results["MobileNetV4"] = {pat: eval_pattern("MobileNetV4", pat, cv_results["MobileNetV4"][pat]) for pat in PATTERN_NAMES}
print("\\nHP terbaik: lr=%g, dropout=%g. Training & evaluasi MobileNetV4 selesai. Bobot tersimpan di %s" % (best_lr, best_drop, cfg.OUTPUT_DIR))
''')

def curve_src(name):
    return f'''# Kurva loss retrain final per pola
h = histories["{name}"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, pat in zip(axes, PATTERN_NAMES):
    hh = h[pat]
    ep = range(1, len(hh["train_loss"]) + 1)
    ax.plot(ep, hh["train_loss"], label="train")
    ax.plot(ep, hh["val_loss"], label="val")
    ax.set_title(f"{{{name}}} - {{pat}} (final)"); ax.set_xlabel("Epoch"); ax.legend()
plt.tight_layout(); plt.show()
'''

set_src(36, curve_src("MobileNetV4"))
set_src(39, curve_src("MobileNetV2"))
set_src(42, curve_src("EfficientNetV2-S"))

for name, idx in [("MobileNetV2", 38), ("EfficientNetV2-S", 41)]:
    set_src(idx, f'''set_seed(SEED)
tune_results["{name}"] = tune("{name}")
display(tune_results["{name}"].round(4))
best_lr, best_drop = tune_results["{name}"].best
cv_results["{name}"] = {{pat: run_single("{name}", pat, best_lr, best_drop) for pat in PATTERN_NAMES}}
trained_models["{name}"] = {{pat: cv_results["{name}"][pat]["model"] for pat in PATTERN_NAMES}}
histories["{name}"] = {{pat: cv_results["{name}"][pat]["hist"] for pat in PATTERN_NAMES}}
results["{name}"] = {{pat: eval_pattern("{name}", pat, cv_results["{name}"][pat]) for pat in PATTERN_NAMES}}
print("\\nHP terbaik: lr=%g, dropout=%g. Training & evaluasi {name} selesai. Bobot tersimpan di %s" % (best_lr, best_drop, cfg.OUTPUT_DIR))
''')

# benchmark_table: model tunggal per pola
src = "".join(cells[25]["source"])
old_b = '''        for pat, fold_models in per_pat.items():
            m = fold_models[1]                 # representatif fold 1
'''
new_b = '''        for pat, m in per_pat.items():
'''
assert old_b in src, "anchor benchmark_table tidak ditemukan"
cells[25]["source"] = src.replace(old_b, new_b).splitlines(keepends=True)

# Grad-CAM: model final bukan fold 1
src = "".join(cells[48]["source"])
old_g = 'cams[pat] = GradCAM(trained_models[main_name][pat][1], min_hw=16)   # bobot fold 1'
new_g = 'cams[pat] = GradCAM(trained_models[main_name][pat], min_hw=16)   # model final'
assert old_g in src, "anchor GradCAM tidak ditemukan"
cells[48]["source"] = src.replace(old_g, new_g).splitlines(keepends=True)

# inisialisasi dict global (cell 25) - tambah tune_results
src = "".join(cells[25]["source"])
old_d = "trained_models, histories, results, cv_results = {}, {}, {}, {}"
new_d = "trained_models, histories, results, cv_results, tune_results = {}, {}, {}, {}, {}"
assert old_d in src, "anchor dict global tidak ditemukan"
cells[25]["source"] = src.replace(old_d, new_d).splitlines(keepends=True)

json.dump(nb, open(NB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("exec cells OK")
```

Jalankan:

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 "C:\Users\daisa\AppData\Local\Temp\opencode\edit_exec.py"
```

Expected: `exec cells OK`

- [ ] **Step 2: Verifikasi Task 4**

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 -c "
import json
nb = json.load(open(r'parkinson_wo_hp_tuning.ipynb', encoding='utf-8'))
srcs = [''.join(c['source']) for c in nb['cells']]
all_src = chr(10).join(srcs)
for tok in ['tune_results[\"MobileNetV4\"] = tune(\"MobileNetV4\")',
            'run_single(\"MobileNetV4\", pat, best_lr, best_drop)',
            'tune_results[\"MobileNetV2\"] = tune(\"MobileNetV2\")',
            'tune_results[\"EfficientNetV2-S\"] = tune(\"EfficientNetV2-S\")',
            '(final)', 'for pat, m in per_pat.items()',
            'GradCAM(trained_models[main_name][pat], min_hw=16)',
            'tune_results = {}, {}, {}, {}, {}']:
    assert tok in all_src, tok
assert '(fold 1)' not in all_src
print('Task4 OK')
"
```

Expected: `Task4 OK`

- [ ] **Step 3: Commit**

```powershell
rtk git add parkinson_wo_hp_tuning.ipynb
rtk git commit -m "feat(notebook): sel eksekusi per arsitektur pakai tune + run_single; benchmark & GradCAM single model"
```

---

### Task 5: Update markdown metodologi

**Files:**
- Modify: `parkinson_wo_hp_tuning.ipynb` cell 0 (judul tabel), 7 (holdout), 21 (SGKF per pola — index lama 19, geser +2), 26 (TAHAP 4 — index lama 24, geser +2), 28 (TAHAP 5 — index lama 26, geser +2), 49 (Ringkasan — index lama 47, geser +2)

Semua markdown lama bergeser +2 (Task 3 sisip 2 cell di index 26).

- [ ] **Step 1: Edit markdown via script**

Tulis `C:\Users\daisa\AppData\Local\Temp\opencode\edit_md.py`:

```python
import json

NB = r"C:\Users\daisa\Desktop\Isaaq Vault\My Project\parkinson\parkinson_wo_hp_tuning.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
cells = nb["cells"]

def repl(idx, old, new):
    src = "".join(cells[idx]["source"])
    assert old in src, f"anchor tidak ditemukan di cell {idx}: {old[:60]}"
    cells[idx]["source"] = src.replace(old, new).splitlines(keepends=True)

# cell 0: tabel tahap
repl(0,
     "| 5 | Split: holdout 80:20 subject-wise; 5-fold StratifiedGroupKFold per pola di data latih | 3.2 |",
     "| 5 | Split: holdout 80:20 subject-wise; grid search HP via 5-fold StratifiedGroupKFold di data latih | 3.2 |")
repl(0,
     "| 7 | Transfer learning 2 tahap (feature extraction → fine-tuning), ensemble 5 fold | 3.6 |",
     "| 7 | Transfer learning 2 tahap (feature extraction → fine-tuning); HP via grid search, retrain 1 model pada seluruh data latih | 3.6 |")

# cell 7: holdout
repl(7,
     "Di dalam 80% data latih, pelatihan memakai **5-fold StratifiedGroupKFold per pola** (lihat TAHAP 4): spiral & meander memakai group = subject_id; circle (1 subjek = 1 citra, group berukuran 1) secara efektif setara StratifiedKFold. Prediksi 5 fold model dirata-rata (ensemble) sebagai prediksi final untuk data uji.",
     "Di dalam 80% data latih, **5-fold StratifiedGroupKFold per pola** dipakai untuk **grid search hyperparameter** (LR × Dropout, skor = mean val_loss; lihat TAHAP 4): spiral & meander memakai group = subject_id; circle (1 subjek = 1 citra, group berukuran 1) secara efektif setara StratifiedKFold. HP terbaik (satu grid global per arsitektur) dipakai untuk **retrain 1 model pada seluruh data latih** (dengan val internal ~15% untuk early stopping), dan prediksi data uji diambil dari **model tunggal** tersebut.")

# cell 21 (TAHAP 4 SGKF, lama 19)
repl(21,
     "Pelatihan tidak memakai val split statis, melainkan **5-fold CV terpisah untuk tiap pola** di dalam data latih:",
     "5-fold CV terpisah untuk tiap pola di dalam data latih dipakai untuk **grid search hyperparameter** (bukan untuk ensemble):")
repl(21,
     "Tiap fold: fold-train dilatih, fold-val dipakai untuk early stopping & ReduceLROnPlateau. Setelah 5 fold selesai, **prediksi probabilitas kelima model dirata-rata (ensemble soft voting)** sebagai prediksi final untuk citra test yang sesuai pola & subjeknya.",
     "Tiap kandidat HP dilatih per fold: fold-train dilatih, fold-val dipakai untuk early stopping & ReduceLROnPlateau; skor kandidat = **mean val_loss** antar fold & pola (protocol ringkas: Tahap 1 = 8 epoch, Tahap 2 = 17 epoch). Kandidat: LR ∈ {1e-4, 3e-4, 1e-3} × Dropout ∈ {0.3, 0.5} → 6 kandidat; grid global per arsitektur (seragam untuk ketiga pola). **Tidak ada bobot yang disimpan selama tuning.** Setelah HP terbaik didapat, satu model diretrain pada seluruh data latih (protocol penuh 50 epoch) dengan val internal ~15% subject-wise, dan prediksi test diambil dari model tunggal tersebut.")

# cell 26 (TAHAP 4 pelatihan, lama 24)
repl(26,
     "Hyperparameter identik ketiga model (tanpa tuning, Tabel 3.3):\n- AdamW lr=0.001, β=(0.9, 0.999)",
     "Hyperparameter struktural mengikuti Tabel 3.3; **LR & Dropout dicari via grid search** (6 kandidat, skor mean val_loss SGKF):\n- AdamW, β=(0.9, 0.999); LR terbaik hasil grid (kandidat 1e-4/3e-4/1e-3)")
repl(26,
     "Setiap arsitektur dilatih **per pola × 5 fold** (3 pola × 5 fold = 15 model per arsitektur); bobot terbaik tiap fold disimpan sebagai `outputs/<nama>_<pola>_fold<k>_best.pt`.",
     "Tuning memakai protocol ringkas (Tahap 1 = 8 epoch + Tahap 2 = 17 epoch, early stopping tetap patience 10). Setelah HP terbaik didapat, **retrain final per pola** pada seluruh data latih dikurangi val internal ~15% (protocol penuh: 15 + 35 epoch); bobot disimpan sebagai `outputs2/<nama>_<pola>_best.pt` (satu model per pola).")

# cell 28 (TAHAP 5, lama 26)
repl(28,
     "Prediksi test = **rata-rata probabilitas 5 fold model** (ensemble) per pola.",
     "Prediksi test = **model tunggal** hasil retrain full-train dengan HP terbaik, per pola.")

# cell 49 (Ringkasan, lama 47)
repl(49,
     "- Pelatihan: **5-fold StratifiedGroupKFold per pola** di dalam 80% data latih (spiral & meander group = subject_id; circle efektif setara StratifiedKFold karena 1 subjek = 1 citra).",
     "- Hyperparameter: **grid search LR × Dropout via 5-fold StratifiedGroupKFold per pola** di dalam 80% data latih (skor = mean val_loss; spiral & meander group = subject_id; circle efektif setara StratifiedKFold karena 1 subjek = 1 citra).")
repl(49,
     "- Prediksi test = **ensemble rata-rata probabilitas 5 fold model** per pola; metrik dilaporkan per pola + pooled.",
     "- Prediksi test = **model tunggal** hasil retrain pada seluruh data latih (val internal ~15% untuk early stopping) dengan HP terbaik per arsitektur; metrik dilaporkan per pola + pooled.")
repl(49,
     "- Bobot terbaik tiap model per pola per fold: `outputs/<nama>_<pola>_fold<k>_best.pt`.",
     "- Bobot model final tiap model per pola: `outputs2/<nama>_<pola>_best.pt`.")

json.dump(nb, open(NB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("markdown OK")
```

Jalankan:

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 "C:\Users\daisa\AppData\Local\Temp\opencode\edit_md.py"
```

Expected: `markdown OK`

- [ ] **Step 2: Verifikasi Task 5**

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 -c "
import json
nb = json.load(open(r'parkinson_wo_hp_tuning.ipynb', encoding='utf-8'))
all_src = chr(10).join(''.join(c['source']) for c in nb['cells'])
for banned in ['ensemble', 'dirata-rata', 'fold<k>_best.pt', 'fold 1']:
    assert banned not in all_src, banned
for need in ['grid search', 'model tunggal', 'mean val_loss', 'outputs2/<nama>_<pola>_best.pt']:
    assert need in all_src, need
print('Task5 OK')
"
```

Expected: `Task5 OK`

- [ ] **Step 3: Commit**

```powershell
rtk git add parkinson_wo_hp_tuning.ipynb
rtk git commit -m "docs(notebook): update markdown metodologi ke HP tuning + single model"
```

---

### Task 6: Smoke test end-to-end + validasi notebook + cleanup

**Files:**
- Create (sementara, dihapus setelahnya): `C:\Users\daisa\AppData\Local\Temp\opencode\smoke_test.py`
- Modify: `parkinson_wo_hp_tuning.ipynb` (hanya jika smoke test menemukan bug)

**Interfaces:**
- Consumes: semua fungsi yang sudah diedit (Task 1–5), dataset sintetis kecil di memori.

- [ ] **Step 1: Tulis smoke test**

Smoke test mengekstrak seluruh code cells notebook, stub-kan modul yang berat (cv2/timm hanya di-stub untuk sel yang tidak perlu), jalankan alur: CFG → split sintetis → make_folds → tune mini (grid 2 kandidat, 2 fold, backbone dummy linear) → make_final_split → run_single → eval_pattern. Backbone asli timm terlalu berat untuk smoke test; gunakan monkeypatch `build` dengan model linear kecil.

Tulis `C:\Users\daisa\AppData\Local\Temp\opencode\smoke_test.py`:

```python
import json, types, sys, importlib.util
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

NB = r"C:\Users\daisa\Desktop\Isaaq Vault\My Project\parkinson\parkinson_wo_hp_tuning.ipynb"
nb = json.load(open(NB, encoding="utf-8"))

# ---- namespace minimal untuk code cells yang diuji ----
ns = {"__name__": "__main__"}

# stub matplotlib/seaborn/tqdm supaya code cells tidak butuh display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from IPython.display import display
display = lambda x: None
ns.update(dict(plt=plt, sns=sns, tqdm=tqdm, display=display, np=np, pd=pd, torch=torch, nn=nn))

# eksekusi cell 2 (import utama), 4 (CFG), 20 (make_folds), 22 (ParkinsonNet+build), 25 (EarlyStopping..fit), 26 (tune+make_final_split), 29 (predict..eval_pattern)
# cell 2 butuh cv2 dkk; stub dulu
for mod in ["cv2", "timm"]:
    if mod not in sys.modules:
        sys.modules[mod] = types.ModuleType(mod)
sys.modules["cv2"].imread = lambda p: np.zeros((10, 10, 3), np.uint8)
sys.modules["cv2"].cvtColor = lambda *a: np.zeros((10, 10, 3), np.uint8)
sys.modules["timm"].create_model = lambda *a, **k: None

exec_codes = [2, 4, 20, 22, 25, 26, 29]
for i in exec_codes:
    src = "".join(nb["cells"][i]["source"])
    try:
        exec(compile(src, f"cell{i}", "exec"), ns)
    except Exception as e:
        print(f"cell {i} GAGAL: {type(e).__name__}: {e}")
        raise

# ---- dataframe sintetis kecil ----
rng = np.random.default_rng(0)
rows = []
for s in range(24):
    label = s % 2
    for pat, n_img in [("spiral", 4), ("meander", 4), ("circle", 1)]:
        for _ in range(n_img):
            rows.append({"image_path": f"img_{len(rows)}.jpg", "subject_id": f"S{s:02d}",
                         "pattern": pat, "label": label})
df = pd.DataFrame(rows)
ns["train_df"] = df[df.index % 5 != 0].reset_index(drop=True)
ns["test_df"]  = df[df.index % 5 == 0].reset_index(drop=True)
ns["PATTERN_NAMES"] = ("spiral", "meander", "circle")
ns["SEED"] = 42

# override transform & dataset supaya tak butuh file gambar
from torch.utils.data import Dataset, DataLoader
class DummyDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        x = torch.rand(3, 32, 32)
        return x, float(self.df.iloc[i].label)
ns["NewHandPDDataset"] = DummyDataset
ns["train_transform"] = ns["eval_transform"] = None
ns["DEVICE"] = torch.device("cpu")
ns["cfg"].BATCH_SIZE = 8
ns["cfg"].N_FOLDS = 2
ns["cfg"].GRID = ((1e-3, 0.3), (1e-2, 0.5))
ns["cfg"].TUNE_STAGE1_EPOCHS = 1
ns["cfg"].TUNE_STAGE2_EPOCHS = 1
ns["cfg"].EARLY_STOP_PATIENCE = 3
ns["cfg"].STAGE1_EPOCHS = 2
ns["cfg"].STAGE2_EPOCHS = 2

# override build dengan model linear kecil (tanpa timm)
def fake_build(name, dropout=None):
    net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 16), nn.ReLU(),
                        nn.Dropout(dropout if dropout is not None else 0.5),
                        nn.Linear(16, 1), nn.Sigmoid())
    class W:
        def freeze(self): pass
        def unfreeze_top(self, n): pass
        def parameters(self): return net.parameters()
        def __call__(self, x): return net(x).squeeze(1)
        def load_state_dict(self, sd): net.load_state_dict(sd)
        def state_dict(self): return net.state_dict()
        def eval(self): net.eval(); return self
        def train(self): net.train(); return self
        def zero_grad(self): net.zero_grad()
        def to(self, dev): return self
    w = W()
    w.net = net
    return w
ns["build"] = fake_build
ns["DataLoader"] = DataLoader

# ---- jalur tuning ----
set_seed = ns["set_seed"]
set_seed(42)
tune_df = ns["tune"]("MobileNetV4")
assert len(tune_df) == 2, tune_df
assert hasattr(tune_df, "best") and len(tune_df.best) == 2
assert "mean_val_loss" in tune_df.columns
assert not any((ns["Path"](ns["cfg"].OUTPUT_DIR) / f"MobileNetV4_{p}_fold{k}_best.pt").exists()
               for p in ns["PATTERN_NAMES"] for k in (1, 2)), "tuning tidak boleh menyimpan bobot"

# ---- split final ----
tr_pat = ns["train_df"][ns["train_df"].pattern == "spiral"].reset_index(drop=True)
tr_part, va_part = ns["make_final_split"](tr_pat)
assert set(tr_part.subject_id) & set(va_part.subject_id) == set()
assert 0.05 < len(va_part) / len(tr_pat) < 0.4

# ---- retrain + prediksi single ----
set_seed(42)
cv = ns["run_single"]("MobileNetV4", "spiral", *tune_df.best)
assert set(cv.keys()) == {"model", "hist", "test_df", "y_proba"}
assert len(cv["y_proba"]) == len(cv["test_df"])
assert np.isfinite(cv["y_proba"]).all()

# ---- eval_pattern (tampilan Agg, tanpa show) ----
ns["eval_pattern"]("MobileNetV4", "spiral", cv)
yt, yp, ypr = ns["results"].get("MobileNetV4", {}).get("spiral", (None,) * 3) if "results" in ns else (None,) * 3
print("SMOKE TEST OK")
```

- [ ] **Step 2: Jalankan smoke test**

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 "C:\Users\daisa\AppData\Local\Temp\opencode\smoke_test.py"
```

Expected: `SMOKE TEST OK` (jika gagal, perbaiki notebook sesuai error lalu ulangi Step 1–2).

Catatan debugging: error umum yang mungkin muncul:
- `NameError: SEED` di cell 2 — SEED didefinisikan di cell 2; jika tidak, set `ns["SEED"] = 42` (sudah).
- `NameError: Path` di cell 4 — Path diimport di cell 2; jika gagal, tambahkan `from pathlib import Path` ke ns.
- Cell 26/29 memakai `train_df` global — sudah di-set di ns sebelum exec? TIDAK: `tune`/`run_single` baru dipanggil SETELAH semua cell di-exec, jadi aman.
- Jika `fit` gagal karena `model.parameters()` dari wrapper W — pastikan wrapper punya `.parameters()`, `.state_dict()`, `.load_state_dict()`, `.zero_grad()` (sudah).

- [ ] **Step 3: Validasi struktur notebook**

```powershell
& ".\ml-env\Scripts\python.exe" -X utf8 -c "
import json
nb = json.load(open(r'parkinson_wo_hp_tuning.ipynb', encoding='utf-8'))
assert nb['nbformat'] == 4
srcs = [''.join(c['source']) for c in nb['cells']]
# tidak ada run_cv / y_proba_ens / fold_models tersisa di cell code
for i, s in enumerate(srcs):
    if nb['cells'][i]['cell_type'] == 'code':
        assert 'run_cv' not in s, i
        assert 'y_proba_ens' not in s, i
        assert 'fold_models' not in s, i
print('NB VALID, cells:', len(nb['cells']))
"
```

Expected: `NB VALID, cells: 50`

- [ ] **Step 4: Hapus file temp & backup**

```powershell
Remove-Item "C:\Users\daisa\AppData\Local\Temp\opencode\edit_cfg.py", "C:\Users\daisa\AppData\Local\Temp\opencode\edit_build.py", "C:\Users\daisa\AppData\Local\Temp\opencode\edit_fit.py", "C:\Users\daisa\AppData\Local\Temp\opencode\insert_tune.py", "C:\Users\daisa\AppData\Local\Temp\opencode\edit_run.py", "C:\Users\daisa\AppData\Local\Temp\opencode\edit_exec.py", "C:\Users\daisa\AppData\Local\Temp\opencode\edit_md.py", "C:\Users\daisa\AppData\Local\Temp\opencode\smoke_test.py" -ErrorAction SilentlyContinue
Remove-Item "parkinson_wo_hp_tuning.ipynb.bak" -ErrorAction SilentlyContinue
```

- [ ] **Step 5: Commit final**

```powershell
rtk git add parkinson_wo_hp_tuning.ipynb
rtk git commit -m "feat(notebook): selesai migrasi ke HP tuning SGKF + retrain single model (smoke tested)"
```

---

## Verifikasi Akhir (setelah semua task)

1. Buka notebook di Jupyter/VS Code → Restart & Run All (opsional, butuh GPU + dataset penuh; menjalankan ±3–4× waktu pipeline lama).
2. Periksa output `tune()` ditampilkan per arsitektur (tabel 6 baris) dan HP terbaik tercetak.
3. Periksa file bobot: hanya `outputs2/<nama>_<pola>_best.pt` (9 file total setelah ketiga arsitektur selesai).
