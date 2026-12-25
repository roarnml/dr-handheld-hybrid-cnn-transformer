# DR Hybrid — Explainable Lightweight Hybrid CNN–Transformer for Early DR Detection

Research codebase for the project:

> *Development and evaluation of an explainable lightweight hybrid CNN–Transformer model
> for early diabetic retinopathy detection on handheld fundus images in low-resource
> primary healthcare settings.*

**Targets (from the paper's Section 3.1):** `< 10M` parameters, `< 100 ms` CPU inference,
quality gate, multi-scale Grad-CAM + attention rollout, focal loss, validation-only
calibration.

---

## Layout

```
configs/
  datasets.yaml          dataset registry — add a new dataset in ~3 lines
  default.yaml           model / training / eval hyper-parameters
src/
  data/
    manifest.py          DatasetManifest schema + checks
    registry.py          dataset registry loader (names, dirs, label maps, splits)
    bands.py             green-channel CLAHE + gamma front-end
    loaders.py           reader: manifest -> (path, grade, quality, source)
  models/                (built in the next step)
  train/                 (built in the next step)
  eval/                  (built in the next step)
  utils/config.py        YAML loader
scripts/
  register_dataset.py    validate + harmonise one dataset into a manifest
kaggle/
  runner_notebook.py     thin Kaggle runner: clone repo -> install -> run entrypoint
tests/
  test_stub.py
```

## Adding another dataset (the headline requirement)

1. Drop the dataset somewhere readable:
   - local: `data/<name>/...`
   - or on Kaggle: add it as a *Kaggle Dataset* to the notebook (`/kaggle/input/<name>`).
2. Add one block to `configs/datasets.yaml`:

   ```yaml
   aptos2019:
     root: /kaggle/input/aptos2019
     labels: data/aptos2019_train.csv     # csv with image + grade columns
     image_col: id_code
     grade_col: diagnosis
     image_dir: train_images
     label_map: {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
     has_quality_labels: false
   ```

3. Run `python scripts/register_dataset.py --datasets all` — it validates the dataset,
   applies the label map, and writes a combined `data/manifest.csv` with a `source`
   column. Every training run reads only that manifest, so the model code does **not**
   change when a dataset is added.

The combined manifest is the single contract between data and model. Add more datasets
→ manifest rows grow → accuracy improves without touching model code.

## Kaggle workflow (free GPU)

Code lives here (GitHub); Kaggle is only the compute engine.

```python
# kaggle/runner_notebook.py — a Kaggle notebook cell, not a file to import
# %run kaggle/runner_notebook.py --repo <user>/dr-handheld-hybrid-cnn-transformer
```

The runner does: clone repo → `pip install -r requirements.txt` → run
`python -m src.train --config configs/default.yaml`. Teammates push to GitHub; Kaggle
never holds the logic.

## Quick start (local sanity, CPU)

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
```

> **Note:** this laptop (i5-4310U, 8 GB RAM, no CUDA) is a dev/debug station only.
> Real training runs on Kaggle T4.
