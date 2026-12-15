"""
Shared by comparison.ipynb and scratch.ipynb: data, split, the ONE cross-validation splitter,
the three pipelines and their search spaces. Nothing is fitted at import time.
"""
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

SEED = 42            # train/test split, the CV splitter and every search's candidate sampling
N_ITER = 20          # search candidates, identical for all three models


def load():
    """Wisconsin Diagnostic Breast Cancer, bundled with scikit-learn. Positive class = malignant."""
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = (data.target == 0).astype(int).rename("malignant")   # sklearn codes malignant as 0; flip it
    return X, y


def split(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def splitter():
    """The one splitter used by every search and by the paired comparison: 5 folds x 5 repeats."""
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)


def pipe(model):
    """Same preprocessing for every model: standardise, then the classifier."""
    return Pipeline([("scale", StandardScaler()), ("model", model)])


MODELS = {
    "KNN": (lambda: KNeighborsClassifier(),
            {"model__n_neighbors": randint(1, 61),
             "model__weights": ["uniform", "distance"],
             "model__metric": ["euclidean", "manhattan"]}),
    "Naive Bayes": (lambda: GaussianNB(),
                    {"model__var_smoothing": loguniform(1e-12, 1e0)}),
    # An SVM has no probabilities of its own; Platt scaling (a sigmoid fitted on internal 5-fold
    # out-of-fold decision values, then one SVC refitted on all the rows it was given) supplies them.
    "SVM": (lambda: CalibratedClassifierCV(SVC(), method="sigmoid", cv=5, ensemble=False),
            {"model__estimator__kernel": ["rbf", "linear"],
             "model__estimator__C": loguniform(1e-3, 1e3),
             "model__estimator__gamma": loguniform(1e-4, 1e1)}),
}
