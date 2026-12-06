"""
score_production.py — Predict new ratings with the saved final model.

From the repository root, after train_final.py:
  python src/score_production.py --input data/movie/trial_input.csv --output data/movie/trial_predictions.csv
The input is a UTF-8 CSV with header UserID,MovieID,Timestamp, one row per rating to predict. Loads the saved
classifier, encoder, and settings from models/movie/final/ and fits nothing. Each input row is described from the
ratings in the data files only, with the saved fallback value and encoder; a rating to predict never enters a history.
Checks the input header first. Writes UserID,MovieID,Timestamp,p_high,prediction, one row per input row, and stops if
a check of the output fails, removing the failed output.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import pyspark.sql.functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.classification import (GBTClassificationModel, LogisticRegressionModel,
                                       RandomForestClassificationModel)

import config
import data
import features
import models

INPUT_SCHEMA = "UserID INT, MovieID INT, Timestamp LONG"
KEYS = ["UserID", "MovieID", "Timestamp"]
OUTPUT_COLUMNS = KEYS + ["p_high", "prediction"]
MODEL_CLASSES = {"logistic": LogisticRegressionModel, "rf": RandomForestClassificationModel,
                 "gbt": GBTClassificationModel}


def check_input(input_path):
    """
    Purpose: Check the input before scoring: the exact header UserID,MovieID,Timestamp, no missing values, and no
             duplicate user-movie pair. Spark reads the columns by position, so a different header must stop the run.
    In: input_path (Path) CSV file
    Out: list of str, the failed checks (empty when all pass)
    """

    inp = pd.read_csv(input_path, encoding="utf-8")
    if list(inp.columns) != KEYS:
        return [f"input header is {list(inp.columns)}, expected {KEYS}"]

    failed = []
    if inp.isna().any().any():
        failed.append("the input has missing values")
    if inp.duplicated(["UserID", "MovieID"]).any():
        failed.append("the input has duplicate user-movie pairs")

    return failed


def load_final(model_dir):
    """
    Purpose: Load the final model saved by train_final.py.
    In: model_dir (Path)
    Out: tuple of (classifier, fitted, settings): fitted is the dict with fallback, genres, and encoder that
         transform_rows expects; settings is the content of settings.json
    """

    settings = json.loads((model_dir / "settings.json").read_text())
    classifier = MODEL_CLASSES[settings["model_type"]].load((model_dir / "classifier").as_posix())
    encoder = PipelineModel.load((model_dir / "encoder").as_posix())
    fitted = {"fallback": settings["fallback"], "genres": settings["genres"], "encoder": encoder}

    return classifier, fitted, settings


def score(spark, input_path, classifier, fitted, threshold):
    """
    Purpose: p_high and the 0/1 prediction of every input row.
    In: spark (SparkSession); input_path (Path) CSV with UserID, MovieID, Timestamp; classifier and fitted from
        load_final; threshold (float)
    Out: pandas DataFrame with UserID, MovieID, Timestamp, p_high, prediction, one row per input row
    """

    rows_df = spark.read.option("header", True).schema(INPUT_SCHEMA).csv(input_path.as_posix())

    # attributes of each input row; left joins keep every row
    _, users_df, movies_df = data.apply_repairs(*data.load_tables(spark))
    rows_df = rows_df.join(users_df, "UserID", "left").join(movies_df, "MovieID", "left").drop("Zip")

    # histories from the ratings in the data files only, with the saved fallback, genres, and encoder
    ratings_df = data.load_ratings(spark)
    scored_df = models.add_p_high(classifier, features.transform_rows(ratings_df, rows_df, fitted))

    return (scored_df.withColumn("prediction", (F.col("p_high") >= threshold).cast("int"))
            .select(OUTPUT_COLUMNS).toPandas())


def check_output(input_path, output_path, threshold):
    """
    Purpose: Check the written output against the input: the same pairs with unchanged keys, no duplicates, valid
             probabilities, and predictions that match the threshold.
    In: input_path, output_path (Path) CSV files; threshold (float)
    Out: list of str, the failed checks (empty when all pass)
    """

    inp = pd.read_csv(input_path, encoding="utf-8")
    out = pd.read_csv(output_path, encoding="utf-8")
    failed = []

    if list(out.columns) != OUTPUT_COLUMNS:
        return [f"header is {list(out.columns)}, expected {OUTPUT_COLUMNS}"]
    if len(out) != len(inp) or out.duplicated(["UserID", "MovieID"]).any():
        failed.append(f"{len(out)} output rows for {len(inp)} input rows, or duplicate pairs")
    if not out.set_index(["UserID", "MovieID"])["Timestamp"].sort_index().equals(
            inp.set_index(["UserID", "MovieID"])["Timestamp"].sort_index()):
        failed.append("the output pairs or timestamps differ from the input")
    if out["p_high"].isna().any() or not out["p_high"].between(0, 1).all():
        failed.append("p_high is missing or outside [0, 1]")
    if not (out["prediction"] == (out["p_high"] >= threshold).astype(int)).all():
        failed.append(f"a prediction does not match p_high >= {threshold}")

    return failed


def main():
    """
    Purpose: Check the input, score it with the saved final model, write the output, and check it.
    In: --input and --output paths from the command line
    Out: none; stops with an error when a check fails, and removes an output that failed its check
    """

    parser = argparse.ArgumentParser(description="Predict new ratings with the saved final model.")
    parser.add_argument("--input", type=Path, default=config.TRIAL_INPUT, help="CSV with UserID,MovieID,Timestamp")
    parser.add_argument("--output", type=Path, default=config.TRIAL_OUTPUT, help="CSV to write")
    args = parser.parse_args()

    failed = check_input(args.input)
    if failed:
        raise SystemExit("The input check failed: " + "; ".join(failed))

    spark = config.spark_session("score_production")
    classifier, fitted, settings = load_final(config.MODEL_DIR)
    threshold = settings["threshold"]
    predictions = score(spark, args.input, classifier, fitted, threshold)
    spark.stop()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False, encoding="utf-8")

    failed = check_output(args.input, args.output, threshold)
    print(f"Scored {len(predictions):,} rows with the {settings['model_type']} model at threshold {threshold}; "
          f"{int(predictions['prediction'].sum()):,} predicted high")
    print(f"Check, output matches input and threshold: {not failed}")
    if failed:
        # a failed output must not be mistaken for a finished one
        args.output.unlink()
        raise SystemExit("The output check failed and the output file was removed: " + "; ".join(failed))


if __name__ == "__main__":
    main()
