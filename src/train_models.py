"""
train_models.py — Select, compare, and interpret the D3 models.

From the repository root:
  python src/train_models.py
Splits the raw ratings by time, builds the selection datasets (fitted on training) and the test-comparison datasets
(fitted on the full training set), trains every candidate, selects one model per type and the final model type by
validation AUC-ROC, chooses each threshold by validation cost, and writes selection.json before computing any test
metric. Then refits both selected models on the full training set, compares them with the D2 baselines on the test
rows, and writes their feature effects.

Writes reports/split_checks.csv, validation_results.csv, threshold_results.csv, selection.json, test_metrics.csv,
feature_effects.csv, and figures/calibration_by_history.png. Each step calls a function in data.py, models.py,
metrics.py, or interpret.py.
"""
import pandas as pd

import config
import data
import features
import interpret
import metrics
import models


def main():
    """
    Purpose: Run the D3 selection and test comparison in order and write their reports.
    In: none
    Out: none
    """

    spark = config.spark_session("train_models")
    config.REPORTS.mkdir(exist_ok=True)
    config.FIGURES.mkdir(exist_ok=True)

    # 1. split the raw ratings by time before building any feature
    train_full_raw, test_raw = data.split(data.load_ratings(spark))
    train_raw, validation_raw = data.split_validation(train_full_raw)

    # selection datasets: histories, fallback, genres, and encoder fitted on the training rows only
    train_df, (validation_df,), _ = features.build_datasets(train_raw, [validation_raw])

    # test-comparison datasets: the same, fitted on the full training set
    train_full_df, (test_df,), fitted_full = features.build_datasets(train_full_raw, [test_raw])
    train_df, validation_df = train_df.cache(), validation_df.cache()
    train_full_df, test_df = train_full_df.cache(), test_df.cache()

    datasets = {"train": train_df, "validation": validation_df, "train_full": train_full_df, "test": test_df}
    data.split_checks(datasets).to_csv(config.REPORTS / "split_checks.csv", index=False)

    # 2. every candidate on the training rows, scored on validation; one per type and the final type
    results, fitted = models.train_candidates(train_df, validation_df)
    results.to_csv(config.REPORTS / "validation_results.csv", index=False)
    selected = models.select_models(results, fitted)
    print(f"Selected: logistic {selected['logistic']['hyperparameters']}, {selected['tree']['type']} "
          f"{selected['tree']['hyperparameters']}; final model {selected['final_model']}")

    # 3. each selected model's threshold by validation cost
    scored = {name: models.add_p_high(selected[name]["model"], validation_df) for name in models.MODEL_TYPES}
    sweeps = {name: metrics.threshold_sweep(df, name) for name, df in scored.items()}
    pd.concat(sweeps.values()).to_csv(config.REPORTS / "threshold_results.csv", index=False)
    thresholds = {name: metrics.best_threshold(sweep) for name, sweep in sweeps.items()}
    print(f"Thresholds: {thresholds}")

    # 4. calibration by history count on validation
    calibration = interpret.calibration_plot(scored, config.FIGURES / "calibration_by_history.png")
    print(calibration.to_string(index=False))

    # every choice is now fixed on validation; record it before any test metric is computed
    models.write_selection(selected, thresholds, features.vector_inputs(fitted_full["genres"]),
                           config.REPORTS / "selection.json")

    # 5. refit both selected models on the full training set
    final_models = {name: models.build_model(selected[name]["type"], selected[name]["hyperparameters"])
                    .fit(train_full_df) for name in models.MODEL_TYPES}

    # 6. both models and both D2 baselines on the test rows, overall and by history group
    metrics.test_comparison(train_full_df, test_df, final_models, thresholds).to_csv(
        config.REPORTS / "test_metrics.csv", index=False)

    # 7. coefficients, odds ratios, standardized effects, and tree importances
    interpret.feature_effects(final_models["logistic"], final_models["tree"], train_full_df).to_csv(
        config.REPORTS / "feature_effects.csv", index=False)

    print("Wrote split_checks.csv, validation_results.csv, threshold_results.csv, selection.json, test_metrics.csv, "
          "feature_effects.csv, and figures/calibration_by_history.png")
    spark.stop()


if __name__ == "__main__":
    main()
