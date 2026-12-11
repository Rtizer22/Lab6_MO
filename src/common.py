import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_validate
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

plot_tree(
    tree_gini.named_steps["model"],
    feature_names=X.columns,
    class_names=["B", "M"],
    filled=True,
    rounded=True,
    fontsize=8
)

sns.heatmap(
        confusion_matrix(y_test, predictions),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["B", "M"],
        yticklabels=["B", "M"]
    )
