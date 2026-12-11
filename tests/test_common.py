import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_validate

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
