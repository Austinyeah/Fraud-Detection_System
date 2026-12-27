"""Model factory matching the estimators compared in the notebook."""

from __future__ import annotations

from sklearn.base import ClassifierMixin
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from fraud_detection.config import (
    ADABOOST_PARAMS,
    DECISION_TREE_PARAMS,
    DEFAULT_MODEL_NAME,
    GRADIENT_BOOST_PARAMS,
    KNN_PARAMS,
    RANDOM_FOREST_PARAMS,
    SGB_PARAMS,
    SUPPORTED_MODELS,
    SVC_PARAMS,
)


def build_decision_tree() -> DecisionTreeClassifier:
    return DecisionTreeClassifier(**DECISION_TREE_PARAMS)


def build_estimator(model_name: str = DEFAULT_MODEL_NAME) -> ClassifierMixin:
    """Return an unfitted classifier for ``model_name``.

    Args:
        model_name: One of ``SUPPORTED_MODELS``. ``decision_tree`` is the default
            because it tied for the best notebook test accuracy and is the
            simplest of those models.

    Raises:
        ValueError: If ``model_name`` is not supported.
    """

    name = model_name.strip().lower()
    if name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose one of: {', '.join(SUPPORTED_MODELS)}"
        )

    if name == "decision_tree":
        return build_decision_tree()
    if name == "random_forest":
        return RandomForestClassifier(**RANDOM_FOREST_PARAMS)
    if name == "ada_boost":
        return AdaBoostClassifier(estimator=build_decision_tree(), **ADABOOST_PARAMS)
    if name == "gradient_boost":
        return GradientBoostingClassifier(**GRADIENT_BOOST_PARAMS)
    if name == "sgb":
        return GradientBoostingClassifier(**SGB_PARAMS)
    if name == "knn":
        return KNeighborsClassifier(**KNN_PARAMS)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
    if name == "svc":
        return SVC(probability=True, **SVC_PARAMS)
    if name == "voting":
        return VotingClassifier(
            estimators=[
                ("svc", SVC(probability=True, **SVC_PARAMS)),
                ("knn", KNeighborsClassifier(**KNN_PARAMS)),
                ("decision_tree", build_decision_tree()),
                ("random_forest", RandomForestClassifier(**RANDOM_FOREST_PARAMS)),
                (
                    "ada_boost",
                    AdaBoostClassifier(estimator=build_decision_tree(), **ADABOOST_PARAMS),
                ),
                ("gradient_boost", GradientBoostingClassifier(**GRADIENT_BOOST_PARAMS)),
                ("sgb", GradientBoostingClassifier(**SGB_PARAMS)),
            ],
            voting="soft",
        )
    raise ValueError(f"Unsupported model '{model_name}'.")
