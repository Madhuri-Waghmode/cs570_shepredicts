# CS570 Project: ShePredicts

**Team**: Saya, Madhuri, Naveena

## Project Overview

The project predicts whether a user will give a movie a high rating (4 or 5 stars): `label = 1` when `Rating >= 4`,
otherwise `0`. Each rating row is one observed rating by one user for one movie. A user-movie pair missing from the
ratings data means there is no recorded rating; it is not a low rating.

- **Deliverable 1 (D1)** inspected and validated the data, defined the target, explored predictors, and planned D2.
- **Deliverable 2 (D2)** built the modeling datasets (history features, fallback values, encoded feature vector) and
  measured two baselines. Results are in [`reports/D2.md`](reports/D2.md).
- **Deliverable 3 (D3)** trains and tunes a logistic regression and a tree-based model, chooses thresholds from costs,
  compares both models with the D2 baselines on the test set, and trains the final model on all ratings for production
  scoring. Results are in [`reports/D3.md`](reports/D3.md).

| Set | Ratings | Rows | Used for |
| :--- | :--- | ---: | :--- |
| Training | before 2000-11-01 | 500,477 | training the candidate models |
| Validation | 2000-11-01 to 2000-11-30 | 290,793 | choosing hyperparameters, model type, and thresholds |
| Test | 2000-12-01 to 2000-12-31 | 113,487 | final comparison with the baselines, used once |
| Production | from 2001-01-01 | held back | the instructor's run of `score_production.py` |

## Repository Contents

- `src/` - the pipeline:
  - `config.py` - every path, date, seed, hyperparameter grid, cost, and the Spark session
  - `data.py` - reads, repairs, and joins the three files, adds the label, and splits by time
  - `features.py` - history features, fallback values, genre and gender columns, encoding, and the feature vector
  - `models.py` - candidate models, validation AUC-ROC, and selection
  - `metrics.py` - confusion counts, metrics, cost, threshold sweep, and the test comparison
  - `interpret.py` - feature effects and the calibration plot
  - `train_models.py`, `train_final.py`, `score_production.py` - the D3 pipeline scripts
  - `check_history.py` - history checks (D2, also part of the D3 pipeline)
  - `build_dataset.py`, `baseline.py`, `evaluate.py` - D2 dataset build and baselines
  - `cs570_helpers.py` - shared course helpers
- `reports/` - `D2.md`, `D3.md`, and the report files written by the scripts (committed exactly as written)
- `figures/` - figures written by the scripts
- `environment_versions.txt` - the versions used to produce the committed reports
- `notebook/D1_deliverables.ipynb` - D1 data checks, exploratory analysis, and the plan for D2
- `CS570_L06_Lab.ipynb` - supporting Spark lab notebook

## Data

The three course-provided development files are **not** stored in Git. Copy them into `data/movie/dev/`:

- `ratings_dev.dat`
- `users_dev.dat`
- `movies_dev.dat` (Latin-1 encoded; `data.py` reads it as `ISO-8859-1`)

The files are headerless and use `::` as the field separator. Ratings from 2001-01-01 onward are held back by the
instructor and are not used. `data/` (including the trial input and output) and `models/` (the saved final model) are
listed in `.gitignore`; `git ls-files data/ models/` must print nothing.

## Setup

The exact versions are in [`environment_versions.txt`](environment_versions.txt): Python 3.14, Java 17, PySpark 4.2.0,
pandas, NumPy, and Matplotlib. Java must be installed and available to Spark; on Windows, set `JAVA_HOME` if Java is
not already discoverable. Spark uses 4 GB of driver memory.

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pyspark==4.2.0 pandas==3.0.3 numpy==2.3.5 matplotlib==3.11.1
```

Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install pyspark==4.2.0 pandas==3.0.3 numpy==2.3.5 matplotlib==3.11.1
```

PySpark may print a warning that pandas 3 is not fully supported; the pipeline runs and its outputs are unaffected.

## Running the D3 Pipeline

With the environment active, run these commands from the repository root, in this order:

```bash
python src/check_history.py
python src/train_models.py
python src/train_final.py
python src/score_production.py --input data/movie/trial_input.csv --output data/movie/trial_predictions.csv
```

| Script | What it does | Writes |
| :--- | :--- | :--- |
| `check_history.py` | Checks that histories use only strictly earlier training ratings and that scoring histories ignore outcomes | `reports/history_check.csv` |
| `train_models.py` | Splits by time, trains every candidate, selects models and thresholds on validation, then compares with the baselines on the test set | `reports/split_checks.csv`, `validation_results.csv`, `threshold_results.csv`, `selection.json`, `test_metrics.csv`, `feature_effects.csv`; `figures/calibration_by_history.png` |
| `train_final.py` | Retrains the selected model on all ratings through 2000-12-31 and saves it | `models/movie/final/`, `data/movie/trial_input.csv` (10 rows) |
| `score_production.py` | Loads the saved model and predicts each input rating; fits nothing and needs no rating; checks its output | the `--output` CSV: `UserID,MovieID,Timestamp,p_high,prediction` |

`score_production.py` accepts any input CSV with header `UserID,MovieID,Timestamp` and absolute or relative
`--input` and `--output` paths. It creates the output folder if needed and overwrites an existing file.

## D2 Scripts

The D2 dataset build and baselines can still be rerun:

```bash
python src/build_dataset.py   # reports/dataset_summary.csv, dataset_sample.csv, vector_positions.csv
python src/baseline.py        # reports/baseline_accuracy.csv
```

A notebook in `notebook/` can import the pipeline modules with:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
```

## Part 2. Models and Hyperparameters

### Decide 1: Tree Model and Hyperparameter Ranges

We compared logistic regression with Gradient-Boosted Trees (GBT). Logistic regression is a simple model, while GBT can learn more complex patterns in the data.

For logistic regression, we tested `regParam` values of 0.01 and 0.1, and `elasticNetParam` values of 0.0 and 0.5. We kept `maxIter=100` and `tol=1e-6` fixed.

For GBT, we tested 20 and 40 iterations, and maximum depths of 3 and 5. We kept `stepSize=0.1` and `seed=42` fixed. This gave us four logistic regression candidates and four GBT candidates.

### Decide 2: Validation Results

We trained the candidates on 500,477 earlier ratings and evaluated them on 290,793 November ratings. A higher AUC-ROC means the model is better at ranking high ratings above lower ratings.

| Model | Hyperparameters | Validation AUC-ROC | Training time (seconds) | Nonzero logistic coefficients |
| :--- | :--- | ---: | ---: | ---: |
| Logistic | `regParam=0.01`, `elasticNetParam=0.0` | 0.7329 | 37 | 53 |
| Logistic | `regParam=0.01`, `elasticNetParam=0.5` | 0.7349 | 27 | 11 |
| Logistic | `regParam=0.1`, `elasticNetParam=0.0` | 0.7313 | 20 | 53 |
| Logistic | `regParam=0.1`, `elasticNetParam=0.5` | **0.7352** | 14 | 2 |
| GBT | `maxIter=20`, `maxDepth=3`, `stepSize=0.1` | 0.7335 | 175 | — |
| GBT | `maxIter=20`, `maxDepth=5`, `stepSize=0.1` | 0.7341 | 279 | — |
| GBT | `maxIter=40`, `maxDepth=3`, `stepSize=0.1` | **0.7349** | 317 | — |
| GBT | `maxIter=40`, `maxDepth=5`, `stepSize=0.1` | 0.7341 | 924 | — |

### Decide 3: Model Selection

The best logistic regression candidate used `regParam=0.1` and `elasticNetParam=0.5`, with a validation AUC-ROC of 0.7352. The best GBT candidate used 40 iterations, depth 3, and a step size of 0.1, with an AUC-ROC of 0.7349.

We selected logistic regression because it had the highest validation AUC-ROC and uses only two nonzero coefficients. The difference between the models is small, so they performed nearly the same on validation data. We did not use the test data to choose the model.




## Workflow

Work is tracked in GitHub issues, done on feature branches, and enters `main` only through pull requests approved by a
teammate. The submitted version is the commit on `main` tagged `d3-final`.
