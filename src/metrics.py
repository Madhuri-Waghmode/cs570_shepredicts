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

    raise NotImplementedError("confusion")


def cost_per_1000(fp, fn, rows):
    """
    Purpose: Cost per 1,000 rows: 1000 × (fp × config.FP_COST + fn × config.FN_COST) / rows.
    In: fp, fn, rows (int)
    Out: float
    """

    raise NotImplementedError("cost_per_1000")


def threshold_sweep(df, model_name):
    """
    Purpose: Confusion counts and cost of the prediction p_high >= t for every t in config.THRESHOLDS.
    In: df (DataFrame) validation rows with label and p_high; model_name (str) "logistic" or "tree"
    Out: pandas DataFrame with model, threshold, rows, tp, fp, tn, fn, cost_per_1000 (4 decimals), one row per threshold
    """

    raise NotImplementedError("threshold_sweep")


def best_threshold(sweep):
    """
    Purpose: The threshold with the lowest validation cost_per_1000. On an exact tie, the lower threshold.
    In: sweep (pandas DataFrame) from threshold_sweep for one model
    Out: float
    """

    raise NotImplementedError("best_threshold")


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

    raise NotImplementedError("classification_metrics")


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

    raise NotImplementedError("test_comparison")
