# Dataset

This project uses the [Kaggle Store-Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only) dataset.

**The data files are NOT included in this repository** (excluded via `.gitignore`). You need to download them from Kaggle before running the notebook.

## Quick reference

| Property | Value |
|---|---|
| Rows | 913,000 |
| Date range | 2013-01-01 to 2017-12-31 |
| Stores | 10 |
| Items | 50 |
| Columns | `date`, `store`, `item`, `sales` |

## How to download

### Option A — Kaggle API (recommended for reproducibility)

1. Create a free [Kaggle account](https://www.kaggle.com).
2. Visit the competition page and click **"Join Competition"** to accept the rules. (This step is required — without it, the API will return 403.)
3. Generate an API token: profile menu → **Settings** → **API** section → **Legacy API Credentials** → **"Create New Token"**. A `kaggle.json` file will download.
4. Place `kaggle.json` at:
   - Linux/Mac: `~/.kaggle/kaggle.json`
   - Windows: `%USERPROFILE%\.kaggle\kaggle.json`
5. Set permissions (Linux/Mac only): `chmod 600 ~/.kaggle/kaggle.json`
6. Download from this directory:
   ```bash
   pip install kaggle
   kaggle competitions download -c demand-forecasting-kernels-only -p .
   unzip demand-forecasting-kernels-only.zip
   ```

### Option B — Manual download

1. Visit the [competition page](https://www.kaggle.com/competitions/demand-forecasting-kernels-only).
2. Click **"Join Competition"** and accept the rules.
3. Click the **Data** tab → **"Download All"** → save the zip file.
4. Extract `train.csv`, `test.csv`, and `sample_submission.csv` into this `data/` directory.

## Expected files after download

```
data/
├── README.md             (this file)
├── train.csv             (~30 MB — the only file the notebook uses)
├── test.csv
└── sample_submission.csv
```
