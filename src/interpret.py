"""
interpret.py — Feature effects of the two selected models and the calibration plot by history count.

The functions that raise NotImplementedError are still to be written; keep their names, arguments, and outputs as the
docstrings state, because train_models.py calls them.
"""


def feature_effects(lr_model, tree_model, train_df):
    """
    Purpose: One row per feature-vector position with the logistic coefficient, its odds ratio exp(coefficient), the
             standard deviation of that position on the training rows, the standardized effect coefficient × train_sd,
             and the tree importance. Names come from h.vector_positions(train_df).
    In: lr_model, tree_model (fitted on train_df); train_df (DataFrame) the full training rows with the features vector
    Out: pandas DataFrame with position, name, coefficient, odds_ratio, train_sd, standardized_effect, tree_importance
         (4 decimals)
    """

    import numpy as np
    import pandas as pd
    import cs570_helpers as h
    from pyspark.ml.stat import Summarizer

    positions = h.vector_positions(train_df)

    coefficients = lr_model.coefficients.toArray()
    importances = tree_model.featureImportances.toArray()

    variance = train_df.select(
        Summarizer.variance(train_df["features"]).alias("variance")
    ).first()["variance"]

    train_sd = np.sqrt(variance.toArray())

    rows = []

    for position, name in positions:
        coefficient = coefficients[position]
        sd = train_sd[position]

        rows.append({
            "position": position,
            "name": name,
            "coefficient": coefficient,
            "odds_ratio": np.exp(coefficient),
            "train_sd": sd,
            "standardized_effect": coefficient * sd,
            "tree_importance": importances[position]
        })

    return pd.DataFrame(rows).round(4)


def calibration_plot(scored, path):
    """
    Purpose: Calibration by history count on the validation rows: for bins of user_count, the observed share of high
             ratings and each model's mean p_high, with the bin sizes. Saves the figure.
    In: scored (dict) model name to validation DataFrame with label, user_count, and p_high; path (Path) PNG file
    Out: pandas DataFrame with one row per bin: bin, rows, observed, and the mean p_high of each model
    """

    raise NotImplementedError("calibration_plot")
