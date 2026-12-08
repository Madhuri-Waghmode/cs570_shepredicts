"""
metrics.py — Confusion counts, classification metrics, cost, the threshold sweep, and the test comparison of D3.

The functions that raise NotImplementedError are still to be written; keep their names, arguments, and outputs as the
docstrings state, because train_models.py calls them. Costs come from config.FP_COST and config.FN_COST.
"""


def confusion(df, prediction_col="prediction"):
    """
    Purpose: Confusion-matrix counts of one 0/1 prediction against label.
    In: df (DataFrame) with label; prediction_col (str or Column) 0/1 prediction
    Out: dict with rows, tp, fp, tn, fn (int)
    """

    from pyspark.sql import functions as F

    pred = F.col(prediction_col) if isinstance(prediction_col, str) else prediction_col
    label = F.col("label")

    counts = df.agg(
        F.count("*").alias("rows"),
        F.count(F.when((pred == 1) & (label == 1), 1)).alias("tp"),
        F.count(F.when((pred == 1) & (label == 0), 1)).alias("fp"),
        F.count(F.when((pred == 0) & (label == 0), 1)).alias("tn"),
        F.count(F.when((pred == 0) & (label == 1), 1)).alias("fn")
    ).first()

    return counts.asDict()


def cost_per_1000(fp, fn, rows):
    """
    Purpose: Cost per 1,000 rows: 1000 × (fp × config.FP_COST + fn × config.FN_COST) / rows.
    In: fp, fn, rows (int)
    Out: float
    """

    import config

    if rows == 0:
        return None

    return 1000.0 * (
        fp * config.FP_COST + fn * config.FN_COST
    ) / rows


def threshold_sweep(df, model_name):
    """
    Purpose: Confusion counts and cost of the prediction p_high >= t for every t in config.THRESHOLDS.
    In: df (DataFrame) validation rows with label and p_high; model_name (str) "logistic" or "tree"
    Out: pandas DataFrame with model, threshold, rows, tp, fp, tn, fn, cost_per_1000 (4 decimals), one row per threshold
    """

    import pandas as pd
    import config
    from pyspark.sql import functions as F

    results = []

    for t in config.THRESHOLDS:
        prediction = (F.col("p_high") >= t).cast("int")

        counts = confusion(df, prediction)

        cost = cost_per_1000(
            counts["fp"],
            counts["fn"],
            counts["rows"]
        )

        results.append({
            "model": model_name,
            "threshold": t,
            **counts,
            "cost_per_1000": cost
        })

    return pd.DataFrame(results).round(4)


def best_threshold(sweep):
    """
    Purpose: The threshold with the lowest validation cost_per_1000. On an exact tie, the lower threshold.
    In: sweep (pandas DataFrame) from threshold_sweep for one model
    Out: float
    """

    ranked = sweep.sort_values(
        by=["cost_per_1000", "threshold"],
        ascending=[True, True]
    )

    return float(ranked.iloc[0]["threshold"])


def classification_metrics(df, prediction_col, score_col=None, p_high_col=None):
    """
    Purpose: Accuracy, precision, recall, F1, AUC-ROC and AUC-PR of score_col, log loss of p_high_col (clipped to
             [1e-15, 1 - 1e-15]), and cost, for one 0/1 prediction. A metric without a score, probability, or
             defined value is None, written as a blank cell.
    In: df (DataFrame) with label; prediction_col (str or Column) 0/1; score_col (str or None) ranking score for the
        AUCs; p_high_col (str or None) probability of label 1 for log loss
    Out: dict with rows, positives, negatives, tp, fp, tn, fn, accuracy, precision, recall, f1, auc_roc, auc_pr,
         log_loss, cost_per_1000 (metrics rounded to 4 decimals)
    """

    from pyspark.sql import functions as F
    from pyspark.ml.evaluation import BinaryClassificationEvaluator

    counts = confusion(df, prediction_col)

    rows = counts["rows"]
    tp = counts["tp"]
    fp = counts["fp"]
    tn = counts["tn"]
    fn = counts["fn"]

    positives = tp + fn
    negatives = tn + fp

    def divide(a, b):
        return a / b if b else None

    accuracy = divide(tp + tn, rows)
    precision = divide(tp, tp + fp)
    recall = divide(tp, positives)
    f1 = divide(2 * tp, 2 * tp + fp + fn)

    auc_roc = None
    auc_pr = None
    log_loss = None

    if score_col is not None and positives > 0 and negatives > 0:
        evaluator = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol=score_col
        )

        auc_roc = evaluator.evaluate(
            df, {evaluator.metricName: "areaUnderROC"}
        )

        auc_pr = evaluator.evaluate(
            df, {evaluator.metricName: "areaUnderPR"}
        )

    if p_high_col is not None and rows > 0:
        p = F.greatest(
            F.lit(1e-15),
            F.least(F.col(p_high_col), F.lit(1 - 1e-15))
        )

        label = F.col("label")

        log_loss = df.select(
            F.avg(
                -(label * F.log(p) +
                  (1 - label) * F.log(1 - p))
            ).alias("log_loss")
        ).first()["log_loss"]

    result = {
        "rows": rows,
        "positives": positives,
        "negatives": negatives,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "log_loss": log_loss,
        "cost_per_1000": cost_per_1000(fp, fn, rows)
    }

    return {
        k: round(v, 4) if isinstance(v, float) else v
        for k, v in result.items()
    }


def test_comparison(train_full_df, test_df, final_models, thresholds):
    """
    Purpose: Compare the two selected models at their thresholds with the two D2 baselines on the test rows: overall,
             on rows with both histories (user_new = 0 and movie_new = 0), and on rows with a fallback (user_new = 1 or
             movie_new = 1). Both baselines are fitted on train_full_df as in D2; the rule's AUCs use movie_avg as the
             score. Log loss is blank for both baselines and both AUCs are blank for the majority baseline.
    In: train_full_df, test_df (DataFrames) from build_datasets(train_full_raw, [test_raw]); final_models (dict)
        "logistic" and "tree" to models refitted on train_full_df; thresholds (dict) "logistic" and "tree" to float
    Out: pandas DataFrame with model, breakdown, and the columns of classification_metrics: 12 rows, the models
         majority, rule, logistic, and tree, each with the breakdowns overall, both_histories, and fallback
    """

    import pandas as pd
    from pyspark.sql import functions as F
    import cs570_helpers as h
    import evaluate
    from baseline import THRESHOLDS
    from models import add_p_high

    majority, _ = h.majority_baseline(
        train_full_df, test_df
    )

    rule_threshold = evaluate.choose_rule_threshold(
        train_full_df, THRESHOLDS
    )

    results = []

    def add_results(name, df, prediction,
                    score=None, probability=None):

        breakdowns = {
            "overall": df,
            "both_histories": df.filter(
                (F.col("user_new") == 0) &
                (F.col("movie_new") == 0)
            ),
            "fallback": df.filter(
                (F.col("user_new") == 1) |
                (F.col("movie_new") == 1)
            )
        }

        for breakdown, subset in breakdowns.items():
            metrics = classification_metrics(
                subset, prediction, score, probability
            )

            results.append({
                "model": name,
                "breakdown": breakdown,
                **metrics
            })

    add_results(
        "majority", test_df, F.lit(majority)
    )

    add_results(
        "rule", test_df,
        (F.col("movie_avg") >= rule_threshold).cast("int"),
        score="movie_avg"
    )

    for name in ["logistic", "tree"]:
        scored = add_p_high(final_models[name], test_df)

        prediction = (
            F.col("p_high") >= thresholds[name]
        ).cast("int")

        add_results(
            name, scored, prediction,
            score="p_high",
            probability="p_high"
        )

    return pd.DataFrame(results)
