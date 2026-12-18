"""
Model definitions for direct AQI category classification.

All models are configured for 6-class classification and trained directly
on the categorical label (see labels.py), never on a regression target.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


def get_xgboost():
    # XGBClassifier has no class_weight constructor argument. Balanced
    # weighting for this model is applied at fit() time instead, via
    # sample_weight computed in src/train.py's _prepare_training_call().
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


def get_lightgbm(class_weight=None):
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
        class_weight=class_weight,
        verbose=-1,  # silence per-tree "[LightGBM] ..." info/warning spam; purely cosmetic
    )


def get_mlp():
    # MLPs are scale-sensitive (unlike the tree models above), and the raw
    # feature set mixes wildly different scales (lat/lon ~28-77, hour 0-24,
    # pressure ~1000, lag PM values 0-900+). Wrapping in a Pipeline with
    # StandardScaler ensures the scaler is fit only on whatever data this
    # model instance is trained on (i.e. the training fold), so no
    # train/test leakage is introduced by this fix.
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=200,
            random_state=42,
        )),
    ])


MODEL_REGISTRY = {
    "random_forest": get_random_forest,
    "xgboost": get_xgboost,
    "lightgbm": get_lightgbm,
    "mlp": get_mlp,
}
