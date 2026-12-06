"""Pipelines and library defaults shared by RQ1 (02), RQ1b (03) and RQ3 (05).

One place builds each model's pipeline, so RQ1b trains exactly the RQ1 pipeline and grid
on a different set of patients.
"""
import inspect
import json

import numpy as np
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from xgboost import XGBClassifier

import config
from tabnet_wrapper import TabNetES


def build_pipeline(name, numerical_cols, categorical_cols, random_state=config.RANDOM_STATE):
    """Preprocessing + model for one of config.MODELS."""
    # adapted from Lecture 1, cell 28 (structure and names)
    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler())])
    numerical_imputer_only = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))])

    preprocessor_non_tree = ColumnTransformer(
        transformers=[("num", numerical_transformer, numerical_cols),
                      ("cat", categorical_transformer, categorical_cols)],
        remainder="passthrough")
    preprocessor_tree = ColumnTransformer(
        transformers=[("num", numerical_imputer_only, numerical_cols),
                      ("cat", categorical_transformer, categorical_cols)],
        remainder="passthrough")

    # random_state fixed, everything else at the library defaults, except the
    # LR iteration budget: lbfgs needs about 103-130 iterations here, the default is 100
    estimators = {
        "LR": LogisticRegression(max_iter=config.LR_MAX_ITER, random_state=random_state),
        "RF": RandomForestClassifier(random_state=random_state, n_jobs=1),
        "XGBoost": XGBClassifier(random_state=random_state, n_jobs=1),
        "TabNet": TabNetES(max_epochs=config.TABNET_MAX_EPOCHS, patience=config.TABNET_PATIENCE,
                           es_size=config.TABNET_ES_SIZE, random_state=random_state),
    }
    preprocessor = preprocessor_tree if name in ("RF", "XGBoost") else preprocessor_non_tree
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimators[name])])


def read_library_defaults():
    """Defaults read from the installed packages, never typed by hand."""
    d = {}
    d["LR"] = {k: v for k, v in LogisticRegression().get_params().items() if k in ("C", "solver", "max_iter")}
    d["RF"] = {k: v for k, v in RandomForestClassifier().get_params().items()
               if k in ("n_estimators", "max_depth", "max_features", "min_samples_leaf")}
    # XGBoost: get_params() returns None, so fit once on toy data and read the booster config
    rng = np.random.default_rng(0)
    toy = XGBClassifier().fit(rng.normal(size=(100, 3)), np.arange(100) % 2)
    cfg = json.loads(toy.get_booster().save_config())
    ttp = cfg["learner"]["gradient_booster"]["tree_train_param"]
    d["XGBoost"] = {"n_estimators": toy.get_booster().num_boosted_rounds(),
                    "learning_rate": float(ttp["eta"]), "max_depth": int(ttp["max_depth"]),
                    "min_child_weight": float(ttp["min_child_weight"]),
                    "tree_method": cfg["learner"]["gradient_booster"]["gbtree_train_param"]["tree_method"]}
    # TabNet: optimizer_params (lr) and the signatures of __init__ and fit
    init = inspect.signature(TabNetClassifier.__init__).parameters
    fit = inspect.signature(TabNetClassifier.fit).parameters
    d["TabNet"] = {"lr": TabNetClassifier().optimizer_params["lr"],
                   **{k: init[k].default for k in ("n_d", "n_a", "n_steps", "gamma", "lambda_sparse")},
                   **{k: fit[k].default for k in ("max_epochs", "patience", "batch_size", "virtual_batch_size")}}
    return d
