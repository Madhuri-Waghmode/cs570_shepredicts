"""
config.py — Every path, date, seed, hyperparameter grid, cost, and the Spark session of the movie project.

Paths are relative to the repository root. The D2 settings and the D3 dates and paths are fixed by the course and the
same for every team. The D3 hyperparameter grids and costs are the team's choices, set before training.
"""
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEV_DIR = REPO_ROOT / "data" / "movie" / "dev"
REPORTS = REPO_ROOT / "reports"
FIGURES = REPO_ROOT / "figures"

# Fixed for every team: training rows before the cutoff, test rows (December 2000) from the cutoff on.
CUTOFF = int(datetime(2000, 12, 1, tzinfo=timezone.utc).timestamp())   # 975628800 seconds
SEED = 42

# The users whose rows are written to reports/dataset_sample.csv: many earlier ratings, few, and none before the cutoff.
SAMPLE_USERS = [673, 745, 20]

# D3 settings
#
#   Set         Ratings                      Used for
#   training    before 2000-11-01            training the candidate models
#   validation  2000-11-01 to 2000-11-30     choosing hyperparameters, model type, and thresholds
#   test        2000-12-01 to 2000-12-31     final comparison with the D2 baselines, used once (CUTOFF above)
#   production  from 2001-01-01              held back for the instructor's run

# Validation split
# Training ratings are before this time; validation ratings are from it until CUTOFF.
VALIDATION_START = int(datetime(2000, 11, 1, tzinfo=timezone.utc).timestamp())   # 2000-11-01 00:00 UTC = 973036800

# Models and hyperparameters

LR_FIXED = {"maxIter": 100, "tol": 1e-6}
LR_GRID = {"regParam": [0.01, 0.1], "elasticNetParam": [0.0, 0.5]}
# Tree model
TREE_TYPE = "gbt"
TREE_GRID = {"maxIter": [20, 40], "maxDepth": [3, 5], "stepSize": [0.1, 0.2]}

# Feature interpretation
# Calibration plot: lower edges of the user_count bins; the last bin is open-ended (0, 1-19, 20-49, ..., 500+).
CALIBRATION_BINS = [0, 1, 20, 50, 100, 200, 500]

# Thresholds and costs
# Candidate thresholds, fixed by the course: 0.10 to 0.90 in steps of 0.05 (17 values). The chosen one is the
# threshold with the lowest validation cost per 1,000 rows.

THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(17)]

# Team choice

FP_COST = 2
FN_COST = 1

# Final model and production
# Production ratings start here; the trial input uses this timestamp.
PRODUCTION_START = int(datetime(2001, 1, 1, tzinfo=timezone.utc).timestamp())    # 2001-01-01 00:00 UTC = 978307200

# train_final.py saves the final model here; score_production.py loads it. Kept out of Git (.gitignore).
MODEL_DIR = REPO_ROOT / "models" / "movie" / "final"
TRIAL_INPUT = REPO_ROOT / "data" / "movie" / "trial_input.csv"
TRIAL_OUTPUT = REPO_ROOT / "data" / "movie" / "trial_predictions.csv"
TRIAL_ROWS = 10


def spark_session(app="cs570-project"):
    """
    Purpose: Start the Spark session of a script: all local cores, 4 GB of memory, timestamps in UTC.
    In: app (str) the application name shown by Spark
    Out: SparkSession
    """

    from pyspark.sql import SparkSession

    os.environ["PYSPARK_PYTHON"] = sys.executable   # the Python workers use this environment
    spark = (SparkSession.builder
             .appName(app)
             .master("local[*]")
             .config("spark.driver.memory", "4g")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.execution.arrow.pyspark.enabled", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    logging.getLogger("py4j").setLevel(logging.ERROR)

    return spark
