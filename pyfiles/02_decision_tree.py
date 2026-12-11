from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import train_test_split, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier
from catboost import CatBoostClassifier


# ---------------------------------------------------------
# Этап 3. Деревья решений
# ---------------------------------------------------------

# Неглубокое дерево с критерием Джини
tree_gini = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", DecisionTreeClassifier(
        max_depth=4,
        criterion="gini",
        random_state=42
    ))
])

tree_gini.fit(X_train, y_train)
tree_pred = tree_gini.predict(X_test)
tree_prob = tree_gini.predict_proba(X_test)[:, 1]

print("\nДерево решений (max_depth=4, gini)")
print("Accuracy:", round(accuracy_score(y_test, tree_pred), 4))
print("Precision:", round(precision_score(y_test, tree_pred), 4))
print("Recall:", round(recall_score(y_test, tree_pred), 4))
print("F1:", round(f1_score(y_test, tree_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, tree_prob), 4))
print("Матрица ошибок:")
print(confusion_matrix(y_test, tree_pred))

X_train_tree = tree_gini.named_steps["imputer"].transform(X_train)

plt.figure(figsize=(22, 10))
plot_tree(
    tree_gini.named_steps["model"],
    feature_names=X.columns,
    class_names=["B", "M"],
    filled=True,
    rounded=True,
    fontsize=8
)
plt.title("Дерево решений, max_depth=4")
plt.tight_layout()
plt.show()


# Дерево без ограничения глубины, но с ограничением листа
tree_leaf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", DecisionTreeClassifier(
        min_samples_leaf=10,
        random_state=42
    ))
])

tree_leaf.fit(X_train, y_train)
leaf_pred = tree_leaf.predict(X_test)

print("\nДерево решений (min_samples_leaf=10)")
print("Accuracy:", round(accuracy_score(y_test, leaf_pred), 4))
print("F1:", round(f1_score(y_test, leaf_pred), 4))


# Сравнение критериев Джини и энтропии
tree_entropy = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", DecisionTreeClassifier(
        max_depth=4,
        criterion="entropy",
        random_state=42
    ))
])

tree_entropy.fit(X_train, y_train)
entropy_pred = tree_entropy.predict(X_test)

print("\nСравнение критериев разбиения")
print("Gini F1:", round(f1_score(y_test, tree_pred), 4))
print("Entropy F1:", round(f1_score(y_test, entropy_pred), 4))
