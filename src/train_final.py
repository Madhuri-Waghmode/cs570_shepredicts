"""
train_final.py — Retrain the selected final model on all ratings and save what production scoring needs.

From the repository root, after train_models.py:
  python src/train_final.py
Reads the final model type, hyperparameters, and threshold from reports/selection.json and changes none of them.
Refits the fallback value, genre list, and encoder on all ratings through 2000-12-31, test set included, trains the
final model on the same ratings, and saves the classifier, encoder, and settings to models/movie/final/. Writes ten
user-movie pairs from ratings_dev.dat to data/movie/trial_input.csv, with Timestamp set to PRODUCTION_START.
"""
import json

import pyspark.sql.functions as F

import config
import data
import features
import models

SELECTION = config.REPORTS / "selection.json"


def final_choice(selection):
    """
    Purpose: The final model's type, hyperparameters, and threshold, as recorded in selection.json.
    In: selection (dict) the content of selection.json
    Out: tuple of (model_type, hyperparameters, threshold): model_type is "logistic", "rf", or "gbt"
    """

    chosen = selection[selection["final_model"]]
    return chosen["type"], chosen["hyperparameters"], chosen["threshold"]


def save_final(classifier, fitted, model_type, threshold, model_dir):
    """
    Purpose: Save the classifier, the fitted encoder, and the settings score_production.py needs, replacing any
             earlier final model.
    In: classifier (fitted Spark model); fitted (dict) with fallback, genres, and encoder from build_datasets;
        model_type (str); threshold (float); model_dir (Path)
    Out: dict, the settings written to settings.json
    """

    model_dir.mkdir(parents=True, exist_ok=True)
    classifier.write().overwrite().save((model_dir / "classifier").as_posix())
    fitted["encoder"].write().overwrite().save((model_dir / "encoder").as_posix())

    settings = {"model_type": model_type, "threshold": threshold, "fallback": fitted["fallback"],
                "genres": fitted["genres"], "vector_inputs": features.vector_inputs(fitted["genres"])}
    (model_dir / "settings.json").write_text(json.dumps(settings, indent=2))

    return settings


def write_trial_input(ratings_df, path):
    """
    Purpose: Write TRIAL_ROWS user-movie pairs from the ratings as a production-style input, with Timestamp set to
             PRODUCTION_START. The pairs are chosen by a seeded hash, so every run picks the same ones.
    In: ratings_df (DataFrame) with UserID and MovieID; path (Path) CSV file
    Out: pandas DataFrame with UserID, MovieID, Timestamp, as written
    """

    pairs = (ratings_df.select("UserID", "MovieID")
             .orderBy(F.xxhash64("UserID", "MovieID", F.lit(config.SEED)), "UserID", "MovieID")
             .limit(config.TRIAL_ROWS).toPandas())
    pairs["Timestamp"] = config.PRODUCTION_START

    path.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(path, index=False, encoding="utf-8")

    return pairs


def main(selection_path=SELECTION):
    """
    Purpose: Retrain the final model on all ratings through 2000-12-31 and save it with the trial input.
    In: selection_path (Path) selection.json written by train_models.py
    Out: none
    """

    selection = json.loads(selection_path.read_text())
    model_type, hyperparameters, threshold = final_choice(selection)
    print(f"Final model: {model_type} {hyperparameters}, threshold {threshold}")

    spark = config.spark_session("train_final")
    ratings_df = data.load_ratings(spark).filter(F.col("Timestamp") < config.PRODUCTION_START)

    # fallback, genres, encoder, and classifier all fitted on the same ratings, test set included
    train_df, _, fitted = features.build_datasets(ratings_df, [])
    classifier = models.build_model(model_type, hyperparameters).fit(train_df)
    settings = save_final(classifier, fitted, model_type, threshold, config.MODEL_DIR)
    print(f"Trained on {train_df.count():,} ratings; fallback {settings['fallback']:.4f}, "
          f"{len(settings['genres'])} genres, {len(settings['vector_inputs'])} vector inputs")

    trial = write_trial_input(ratings_df, config.TRIAL_INPUT)
    print(f"Saved the final model to {config.MODEL_DIR.relative_to(config.REPO_ROOT)}; "
          f"wrote {len(trial)} trial rows to {config.TRIAL_INPUT.relative_to(config.REPO_ROOT)}")
    spark.stop()


if __name__ == "__main__":
    main()
