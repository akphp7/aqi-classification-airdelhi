"""
Model definitions for direct AQI category classification.

All models are configured for 6-class classification and trained directly
on the categorical label (see labels.py), never on a regression target.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False


def get_random_forest(class_weight=None):
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
        class_weight=class_weight,
    )


def get_xgboost(sample_weight_supported=True):
    if not HAS_XGB:
        raise ImportError("xgboost not installed - pip install xgboost")
    return xgb.XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=6,
        random_state=42,
        n_jobs=-1,
        eval_metric="mlogloss",
    )


def get_lightgbm():
    if not HAS_LGB:
        raise ImportError("lightgbm not installed - pip install lightgbm")
    return lgb.LGBMClassifier(
        n_estimators=400,
        max_depth=-1,
        learning_rate=0.05,
        num_leaves=63,
        objective="multiclass",
        num_class=6,
        random_state=42,
        n_jobs=-1,
    )


def get_mlp():
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=1e-3,
        max_iter=200,
        random_state=42,
    )


MODEL_REGISTRY = {
    "random_forest": get_random_forest,
    "xgboost": get_xgboost,
    "lightgbm": get_lightgbm,
    "mlp": get_mlp,
}
