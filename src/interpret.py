"""
interpret.py — Feature effects of the two selected models and the calibration plot by history count.

The functions that raise NotImplementedError are still to be written; keep their names, arguments, and outputs as the
docstrings state, because train_models.py calls them.
"""
import matplotlib

matplotlib.use("Agg")   # write figures to files; no window is needed
import matplotlib.pyplot as plt
import pandas as pd
import pyspark.sql.functions as F

import config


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

    edges = config.CALIBRATION_BINS
    labels = [f"{lo}" if hi == lo + 1 else f"{lo}-{hi - 1}" for lo, hi in zip(edges, edges[1:])] + [f"{edges[-1]}+"]

    # the bin of each row: the last lower edge that user_count reaches
    bin_col = F.lit(0)
    for i, lo in enumerate(edges[1:], start=1):
        bin_col = F.when(F.col("user_count") >= lo, i).otherwise(bin_col)

    # rows and observed share are the same for every model; each model adds its mean p_high
    table = None
    for name, df in scored.items():
        per_bin = (df.groupBy(bin_col.alias("bin_index"))
                   .agg(F.count("*").alias("rows"), F.avg("label").alias("observed"), F.avg("p_high").alias(name))
                   .toPandas())
        table = per_bin if table is None else table.merge(per_bin[["bin_index", name]], on="bin_index")
    table = table.sort_values("bin_index").reset_index(drop=True)
    table.insert(0, "bin", [labels[i] for i in table["bin_index"]])
    table = table.drop(columns="bin_index").round(4)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(table))
    ax.plot(x, table["observed"], marker="o", color="black", linewidth=2, label="observed share of high ratings")
    for name in scored:
        ax.plot(x, table[name], marker="s", linestyle="--", label=f"{name}: mean p_high")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{b}\n(n={n:,})" for b, n in zip(table["bin"], table["rows"])])
    ax.set_xlabel("user's earlier ratings (user_count) and rows per bin")
    ax.set_ylabel("share of high ratings (label = 1)")
    ax.set_title("Calibration by user history on the validation set")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)

    return table
