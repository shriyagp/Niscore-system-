"""Model factory: one place that defines every estimator used in the project."""

from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from nids.config import (
    ISOLATION_FOREST_PARAMS,
    LGBM_PARAMS,
    MLP_PARAMS,
    RANDOM_STATE,
    RF_PARAMS,
    XGB_PARAMS,
)


def binary_model_zoo() -> dict:
    """Candidate models for normal-vs-anomaly (binary) classification."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "naive_bayes": GaussianNB(),
        "knn": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "decision_tree": DecisionTreeClassifier(max_depth=20, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(**RF_PARAMS),
        "xgboost": XGBClassifier(**{**XGB_PARAMS, "eval_metric": "logloss"}),
        "lightgbm": LGBMClassifier(**LGBM_PARAMS),
        "mlp": MLPClassifier(**MLP_PARAMS),
    }


def multiclass_model(n_classes: int) -> XGBClassifier:
    """Attack-family classifier: normal / DoS / Probe / R2L / U2R."""
    return XGBClassifier(**{**XGB_PARAMS, "objective": "multi:softprob", "num_class": n_classes})


def anomaly_model() -> IsolationForest:
    """Unsupervised detector — flags traffic that doesn't resemble anything
    seen in training, useful for catching attack types the classifiers were
    never trained on (zero-day style detection)."""
    return IsolationForest(**ISOLATION_FOREST_PARAMS)
