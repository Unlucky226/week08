# Project 8: KNN vs Naive Bayes vs SVM

Dataset: Breast Cancer Wisconsin (Diagnostic), 569 patients, 30 numeric features of cell nuclei measured from digitised fine-needle-aspirate images; 212 malignant, 357 benign. Source: UCI Machine Learning Repository (Wolberg, Mangasarian, Street and Street, 1995), licensed CC BY 4.0. It ships with scikit-learn as sklearn.datasets.load_breast_cancer, so there is nothing to download.

Seeds: random_state 42 for the stratified train/test split, for the one RepeatedStratifiedKFold splitter (5 folds x 5 repeats) shared by every search and the paired comparison, and for each of the three RandomizedSearchCV runs (20 candidates each). KNN, Naive Bayes and the SVM have no randomness of their own; the SVM's Platt calibration uses unshuffled internal folds.

To run: install numpy, pandas, scipy and scikit-learn 1.2 or newer, keep common.py in this folder, run comparison.ipynb first (about 20 seconds; it writes tuned.json), then scratch.ipynb (a few seconds; it reads tuned.json).

Files: comparison.ipynb has the audit, deployment, fairness conditions, tuning, paired comparison, single test evaluation, costs, explanations and calibration; scratch.ipynb has the three from-scratch implementations, each asserted equal to scikit-learn; decision.md has the decision and the comparison's limitations; common.py has the shared data, split, splitter and search spaces.
