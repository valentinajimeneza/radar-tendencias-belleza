# -*- coding: utf-8 -*-
"""Familias de modelos probadas. Todas reciben la matriz de senales y devuelven probabilidad."""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def _escalado(final):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler()), ("m", final)])


def _crudo(final):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("m", final)])


def logistica(C=1.0, penalty="l2", l1_ratio=None, balanced=False):
    solver = "saga" if penalty == "elasticnet" else ("liblinear" if penalty == "l1" else "lbfgs")
    return _escalado(LogisticRegression(C=C, penalty=penalty, l1_ratio=l1_ratio, solver=solver, max_iter=5000,
                                        class_weight="balanced" if balanced else None))


def logistica_splines(C=1.0, n_knots=4, degree=3, balanced=False):
    """Logistica con cada senal expandida en curvas suaves (modelo aditivo generalizado aproximado)."""
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler()),
                     ("spl", SplineTransformer(n_knots=n_knots, degree=degree, extrapolation="linear")),
                     ("m", LogisticRegression(C=C, max_iter=5000, class_weight="balanced" if balanced else None))])


def bayes_ingenuo():
    return _escalado(GaussianNB())


def vecinos(k=60, pesos="distance"):
    return _escalado(KNeighborsClassifier(n_neighbors=k, weights=pesos))


def svm_rbf(C=1.0, gamma="scale", balanced=True):
    return _escalado(SVC(C=C, gamma=gamma, probability=True, class_weight="balanced" if balanced else None,
                         random_state=0))


def arbol(max_depth=4, min_samples_leaf=20, balanced=False):
    return _crudo(DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                         class_weight="balanced" if balanced else None, random_state=0))


def bosque(n=500, max_depth=None, min_samples_leaf=5, max_features="sqrt", balanced=False):
    return _crudo(RandomForestClassifier(n_estimators=n, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                         max_features=max_features, n_jobs=-1, random_state=0,
                                         class_weight="balanced_subsample" if balanced else None))


def extra_arboles(n=500, max_depth=None, min_samples_leaf=5, max_features="sqrt", balanced=False):
    return _crudo(ExtraTreesClassifier(n_estimators=n, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                       max_features=max_features, n_jobs=-1, random_state=0,
                                       class_weight="balanced_subsample" if balanced else None))


def hist_gb(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=20, l2=0.0, balanced=False):
    return HistGradientBoostingClassifier(learning_rate=learning_rate, max_iter=max_iter,
                                          max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
                                          l2_regularization=l2, random_state=0,
                                          class_weight="balanced" if balanced else None)


def lightgbm(**kw):
    import lightgbm as lgb
    base = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=0, n_jobs=4)
    base.update(kw)
    return lgb.LGBMClassifier(**base)


def xgboost(**kw):
    import xgboost as xgb
    base = dict(n_estimators=300, learning_rate=0.03, max_depth=3, min_child_weight=3, subsample=0.8,
                colsample_bytree=0.8, reg_lambda=1.0, eval_metric="logloss", random_state=0, n_jobs=4,
                tree_method="hist")
    base.update(kw)
    return xgb.XGBClassifier(**base)


def red_neuronal(capas=(16,), alpha=1e-2):
    return _escalado(MLPClassifier(hidden_layer_sizes=capas, alpha=alpha, max_iter=2000, early_stopping=False,
                                   random_state=0))


FAMILIAS = {
    "Logistica L2": lambda: logistica(),
    "Logistica L1": lambda: logistica(C=0.3, penalty="l1"),
    "Logistica red elastica": lambda: logistica(C=0.3, penalty="elasticnet", l1_ratio=0.5),
    "Logistica con curvas (splines)": lambda: logistica_splines(C=0.3),
    "Bayes ingenuo": bayes_ingenuo,
    "Vecinos (k=60)": lambda: vecinos(60),
    "SVM radial": lambda: svm_rbf(),
    "Arbol de decision": lambda: arbol(),
    "Bosque aleatorio": lambda: bosque(),
    "Arboles extremos": lambda: extra_arboles(),
    "Gradient boosting (sklearn)": lambda: hist_gb(),
    "LightGBM": lambda: lightgbm(),
    "XGBoost": lambda: xgboost(),
    "Red neuronal (16)": lambda: red_neuronal(),
}
