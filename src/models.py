"""
models.py — The candidate models of D3: build, train on the training set, score on the validation set, and select.

add_p_high is complete and shared by every module. The functions that raise NotImplementedError are still to be
written; keep their names, arguments, and outputs as the docstrings state, because train_models.py, metrics.py,
interpret.py, and train_final.py call them.
"""
from pyspark.ml.functions import vector_to_array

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

    raise NotImplementedError("build_model")


def train_candidates(train_df, validation_df):
    """
    Purpose: Fit every candidate of config.LR_GRID and config.TREE_GRID on the training rows and measure validation
             AUC-ROC on p_high, training time, and, for logistic regression, the number of nonzero coefficients.
    In: train_df, validation_df (DataFrames) from build_datasets(train_raw, [validation_raw])
    Out: tuple of (results, fitted). results is a pandas DataFrame with one row per candidate and the columns model,
         hyperparameters (JSON text), auc_roc (4 decimals), training_seconds (whole seconds), nonzero_coefficients
         (blank for trees). fitted is a list of the fitted models in the same order as the rows of results.
    """

    raise NotImplementedError("train_candidates")


def select_models(results, fitted):
    """
    Purpose: Select one candidate per model type, and then the final model type, by the highest validation AUC-ROC.
    In: results, fitted from train_candidates
    Out: dict with "logistic" and "tree", each a dict with type ("logistic", "rf", or "gbt"), hyperparameters (dict),
         validation_auc_roc (float), and model (the fitted model), and "final_model" ("logistic" or "tree")
    """

    raise NotImplementedError("select_models")


def write_selection(selected, thresholds, vector_inputs, path):
    """
    Purpose: Write selection.json: for each model type its type, hyperparameters, validation AUC-ROC, and threshold;
             the final model type, FP and FN costs, seed, and feature-vector inputs.
    In: selected from select_models; thresholds (dict) "logistic" and "tree" to float; vector_inputs (list of str);
        path (Path)
    Out: dict, the JSON content that was written
    """

    raise NotImplementedError("write_selection")
