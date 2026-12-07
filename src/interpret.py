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

    import pandas as pd
    import matplotlib.pyplot as plt
    from pyspark.sql import functions as F

    result = None
    bins = ["0", "1-5", "6-20", "21-50", "51+"]

    for name, df in scored.items():
        grouped = df.withColumn(
            "bin",
            F.when(F.col("user_count") == 0, "0")
            .when(F.col("user_count") <= 5, "1-5")
            .when(F.col("user_count") <= 20, "6-20")
            .when(F.col("user_count") <= 50, "21-50")
            .otherwise("51+")
        )

        summary = grouped.groupBy("bin").agg(
            F.count("*").alias("rows"),
            F.avg("label").alias("observed"),
            F.avg("p_high").alias(name)
        ).toPandas()

        if result is None:
            result = summary
        else:
            result = result.merge(
                summary[["bin", name]],
                on="bin",
                how="left"
            )

    result["bin"] = pd.Categorical(
        result["bin"], categories=bins, ordered=True
    )

    result = result.sort_values("bin").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        result["bin"], result["observed"],
        marker="o", label="Observed"
    )

    for name in scored:
        ax.plot(
            result["bin"], result[name],
            marker="o", label=name
        )

    ax.set_xlabel("User History Count")
    ax.set_ylabel("Probability of High Rating")
    ax.set_title("Calibration by History Count")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)

    ax.set_xticks(range(len(result)))
    ax.set_xticklabels([
        f"{b}\n(n={n})"
        for b, n in zip(result["bin"], result["rows"])
    ])

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    return result.round(4)
