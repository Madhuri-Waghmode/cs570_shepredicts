"""
models.py — The candidate models of D3: build, train on the training set, score on the validation set, and select.

add_p_high is shared by every module; the remaining functions implement the validation search and final selection.
"""
import itertools
import json
import time

import pandas as pd
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

import config

# The two model types compared in D3. selected and selection.json use these keys.
MODEL_TYPES = ["logistic", "tree"]


def add_p_high(model, df):
    """
    Purpose: Score rows with a fitted classifier and add p_high, the predicted probability of label 1.
             Spark also adds a prediction column at its own 0.5 threshold; use p_high with the selected threshold
             instead.
    In: model (fitted Spark classification model); df (DataFrame) with the features vector
    Out: DataFrame with rawPrediction, probability, prediction, and p_high (float) added
    """

    return model.transform(df).withColumn("p_high", vector_to_array("probability")[1])


def build_model(model_type, hyperparameters):
    """
    Purpose: An unfitted classifier of one type with the given hyperparameters, plus the fixed settings from config:
             LR_FIXED for logistic regression and SEED for trees. Reads features and label.
    In: model_type (str) "logistic", "rf", or "gbt"; hyperparameters (dict) parameter name to value
    Out: unfitted LogisticRegression, RandomForestClassifier, or GBTClassifier
    """

    if model_type == "logistic":
        fixed = config.LR_FIXED
        if set(hyperparameters) & set(fixed):
            raise ValueError("Logistic hyperparameters cannot override config.LR_FIXED")
        return LogisticRegression(
            featuresCol="features",
            labelCol="label",
            **fixed,
            **hyperparameters,
        )

    if model_type == "rf":
        if "seed" in hyperparameters:
            raise ValueError("Tree seed is fixed by config.SEED")
        return RandomForestClassifier(
            featuresCol="features",
            labelCol="label",
            seed=config.SEED,
            **hyperparameters,
        )

    if model_type == "gbt":
        if "seed" in hyperparameters:
            raise ValueError("Tree seed is fixed by config.SEED")
        return GBTClassifier(
            featuresCol="features",
            labelCol="label",
            seed=config.SEED,
            **hyperparameters,
        )

    raise ValueError(f"Unknown model type: {model_type!r}")


def _grid_candidates(grid):
    """Return each grid combination in config insertion order."""

    if not grid or any(not values for values in grid.values()):
        raise ValueError("Model hyperparameter grids must contain at least one value per parameter")

    names = list(grid)
    return [
        dict(zip(names, values))
        for values in itertools.product(*(grid[name] for name in names))
    ]


def train_candidates(train_df, validation_df):
    """
    Purpose: Fit every candidate of config.LR_GRID and config.TREE_GRID on the training rows and measure validation
             AUC-ROC on p_high, training time, and, for logistic regression, the number of nonzero coefficients.
    In: train_df, validation_df (DataFrames) from build_datasets(train_raw, [validation_raw])
    Out: tuple of (results, fitted). results is a pandas DataFrame with one row per candidate and the columns model,
         hyperparameters (JSON text), auc_roc (4 decimals), training_seconds (whole seconds), nonzero_coefficients
         (blank for trees). fitted is a list of the fitted models in the same order as the rows of results.
    """

    candidates = [
        ("logistic", "logistic", params)
        for params in _grid_candidates(config.LR_GRID)
    ]
    candidates.extend(
        ("tree", config.TREE_TYPE, params)
        for params in _grid_candidates(config.TREE_GRID)
    )

    evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="p_high",
        metricName="areaUnderROC",
    )
    results = []
    fitted = []

    for selection_key, estimator_type, hyperparameters in candidates:
        estimator = build_model(estimator_type, hyperparameters)
        started = time.perf_counter()
        model = estimator.fit(train_df)
        training_seconds = round(time.perf_counter() - started)

        validation = add_p_high(model, validation_df)
        auc_roc = evaluator.evaluate(validation.select("label", "p_high"))
        nonzero_coefficients = None
        if selection_key == "logistic":
            nonzero_coefficients = int((model.coefficients.toArray() != 0).sum())

        results.append({
            "model": selection_key,
            "hyperparameters": json.dumps(hyperparameters, sort_keys=True),
            "auc_roc": round(float(auc_roc), 4),
            "training_seconds": training_seconds,
            "nonzero_coefficients": nonzero_coefficients,
        })
        fitted.append(model)
        print(
            f"{selection_key} {hyperparameters}: AUC-ROC {auc_roc:.4f}, "
            f"training {training_seconds}s",
            flush=True,
        )

    results_df = pd.DataFrame(
        results,
        columns=[
            "model",
            "hyperparameters",
            "auc_roc",
            "training_seconds",
            "nonzero_coefficients",
        ],
    )
    results_df["nonzero_coefficients"] = results_df["nonzero_coefficients"].astype("Int64")
    return results_df, fitted


def select_models(results, fitted):
    """
    Purpose: Select one candidate per model type, and then the final model type, by the highest validation AUC-ROC.
    In: results, fitted from train_candidates
    Out: dict with "logistic" and "tree", each a dict with type ("logistic", "rf", or "gbt"), hyperparameters (dict),
         validation_auc_roc (float), and model (the fitted model), and "final_model" ("logistic" or "tree")
    """

    if len(results) != len(fitted):
        raise ValueError("Each validation result must have exactly one fitted model")

    selected = {}
    for model_key in MODEL_TYPES:
        candidates = [
            index for index, row in enumerate(results.to_dict("records"))
            if row["model"] == model_key
        ]
        if not candidates:
            raise ValueError(f"No validation candidates found for {model_key!r}")

        best_index = max(
            candidates,
            key=lambda index: (float(results.iloc[index]["auc_roc"]), -index),
        )
        best = results.iloc[best_index]
        selected[model_key] = {
            "type": "logistic" if model_key == "logistic" else config.TREE_TYPE,
            "hyperparameters": json.loads(best["hyperparameters"]),
            "validation_auc_roc": float(best["auc_roc"]),
            "model": fitted[best_index],
        }

    selected["final_model"] = max(
        MODEL_TYPES,
        key=lambda name: (selected[name]["validation_auc_roc"], name == "logistic"),
    )
    return selected


def write_selection(selected, thresholds, vector_inputs, path):
    """
    Purpose: Write selection.json: for each model type its type, hyperparameters, validation AUC-ROC, and threshold;
             the final model type, FP and FN costs, seed, and feature-vector inputs.
    In: selected from select_models; thresholds (dict) "logistic" and "tree" to float; vector_inputs (list of str);
        path (Path)
    Out: dict, the JSON content that was written
    """

    if set(thresholds) != set(MODEL_TYPES):
        raise ValueError("Thresholds must be provided for logistic and tree")

    selection = {
        name: {
            "type": selected[name]["type"],
            "hyperparameters": selected[name]["hyperparameters"],
            "validation_auc_roc": round(selected[name]["validation_auc_roc"], 4),
            "threshold": float(thresholds[name]),
        }
        for name in MODEL_TYPES
    }
    selection.update({
        "final_model": selected["final_model"],
        "fp_cost": config.FP_COST,
        "fn_cost": config.FN_COST,
        "seed": config.SEED,
        "vector_inputs": list(vector_inputs),
    })

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return selection
