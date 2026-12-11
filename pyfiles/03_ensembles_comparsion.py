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
# Этап 4. Ансамблевые модели
# ---------------------------------------------------------

models = {
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        bootstrap=True,
        oob_score=True
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42
    ),
    "CatBoost": CatBoostClassifier(
        iterations=200,
        depth=4,
        learning_rate=0.05,
        loss_function="Logloss",
        verbose=False,
        random_seed=42
    )
}

results = []
fitted_models = {}

for model_name, model in models.items():
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model)
    ])

    # Кросс-валидация на обучающей выборке
    cv_result = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring={
            "roc_auc": "roc_auc",
            "f1": "f1",
            "recall": "recall"
        },
        n_jobs=1
    )

    pipeline.fit(X_train, y_train)
    fitted_models[model_name] = pipeline

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    test_roc_auc = roc_auc_score(y_test, probabilities)
    test_f1 = f1_score(y_test, predictions)
    test_recall = recall_score(y_test, predictions)

    oob_roc_auc = np.nan
    if model_name == "Extra Trees":
        # OOB-оценка доступна у Extra Trees при bootstrap=True
        oob_predictions = pipeline.named_steps["model"].oob_decision_function_[:, 1]
        valid_rows = ~np.isnan(oob_predictions)
        oob_roc_auc = roc_auc_score(
            y_train.iloc[valid_rows],
            oob_predictions[valid_rows]
        )

    results.append({
        "Model": model_name,
        "OOB ROC-AUC": oob_roc_auc,
        "CV ROC-AUC": cv_result["test_roc_auc"].mean(),
        "Test ROC-AUC": test_roc_auc,
        "Test F1": test_f1,
        "Test Recall": test_recall
    })

    print(f"\n{model_name}")
    print("Средний CV ROC-AUC:", round(cv_result["test_roc_auc"].mean(), 4))
    print("Средний CV F1:", round(cv_result["test_f1"].mean(), 4))
    print("Средний CV Recall:", round(cv_result["test_recall"].mean(), 4))
    print("\nОтчёт классификации:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["B", "M"]
    ))
    print("Матрица ошибок:")
    print(confusion_matrix(y_test, predictions))

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        confusion_matrix(y_test, predictions),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["B", "M"],
        yticklabels=["B", "M"]
    )
    plt.title(f"Матрица ошибок: {model_name}")
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.tight_layout()
    plt.show()


results_df = pd.DataFrame(results)
print("\nСравнение ансамблевых моделей:")
print(results_df.to_string(index=False))

best_model_name = results_df.sort_values(
    "CV ROC-AUC",
    ascending=False
).iloc[0]["Model"]

best_model = fitted_models[best_model_name]
print("\nЛучшая модель по CV ROC-AUC:", best_model_name)


# ---------------------------------------------------------
# Этап 5. Важность признаков и SHAP
# ---------------------------------------------------------

# Для анализа используем лучшую ансамблевую модель
final_model = best_model.named_steps["model"]
feature_importances = final_model.feature_importances_

importance_df = pd.DataFrame({
    "Признак": X.columns,
    "Важность": feature_importances
}).sort_values("Важность", ascending=False)

print("\nТоп-15 важных признаков:")
print(importance_df.head(15).to_string(index=False))

plt.figure(figsize=(10, 7))
sns.barplot(
    data=importance_df.head(15),
    x="Важность",
    y="Признак"
)
plt.title(f"Топ-15 важных признаков: {best_model_name}")
plt.tight_layout()
plt.show()

# SHAP-анализ
X_train_imputed = best_model.named_steps["imputer"].transform(X_train)
X_test_imputed = best_model.named_steps["imputer"].transform(X_test)

# Для ускорения анализа используем часть тестовой выборки
X_shap = pd.DataFrame(
    X_test_imputed[:100],
    columns=X.columns
)

explainer = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_shap)

# Для бинарной классификации
if isinstance(shap_values, list):
    shap_values = shap_values[1]

if len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, 1]

shap.summary_plot(shap_values, X_shap)
