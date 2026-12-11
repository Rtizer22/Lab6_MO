# Лабораторная работа №6
# Деревья решений и ансамблевые методы
# Датасет Breast Cancer Wisconsin (Diagnostic)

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
# Этап 0. Загрузка и первичный анализ данных
# ---------------------------------------------------------

DATA_PATH = Path(__file__).resolve().parent / "Breast_Cancer_Dataset.csv"

df = pd.read_csv(DATA_PATH)

# Удаляем технические столбцы, которые не содержат полезных признаков
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")

print("Размер датасета:", df.shape)
print("\nТипы данных:")
print(df.dtypes)

print("\nПервые пять строк:")
print(df.head())

target = "diagnosis"

print("\nКоличество пропусков:")
print(df.isnull().sum())

print("\nДоля пропусков:")
print((df.isnull().mean() * 100).round(2))

print("\nРаспределение классов:")
print(df[target].value_counts())

class_counts = df[target].value_counts()
imbalance_ratio = class_counts.max() / class_counts.min()
print("\nКоэффициент дисбаланса:", round(imbalance_ratio, 2))

if imbalance_ratio > 3:
    print("Обнаружен сильный дисбаланс классов")
else:
    print("Сильного дисбаланса классов нет")

X = df.drop(columns=[target])
y = df[target].map({"B": 0, "M": 1})

if y.isna().any():
    raise ValueError("В столбце diagnosis найдены неизвестные значения")

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

print("\nЧисловые признаки:", len(numeric_features))
print("Категориальные признаки:", categorical_features)


# ---------------------------------------------------------
# Этап 1. Разведочный анализ данных
# ---------------------------------------------------------

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x=target)
plt.title("Распределение диагнозов")
plt.xlabel("Диагноз (B — доброкачественная, M — злокачественная)")
plt.ylabel("Количество")
plt.tight_layout()
plt.show()

# Гистограммы числовых признаков
df[numeric_features].hist(figsize=(18, 14), bins=20)
plt.suptitle("Распределение числовых признаков")
plt.tight_layout()
plt.show()

# Диаграммы размаха для нескольких признаков
box_features = ["radius_mean", "texture_mean", "perimeter_mean", "area_mean"]

plt.figure(figsize=(12, 6))
sns.boxplot(data=df[box_features])
plt.title("Диаграммы размаха признаков")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

# Связь признака с целевой переменной
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x=target, y="radius_mean")
plt.title("Связь среднего радиуса опухоли с диагнозом")
plt.xlabel("Диагноз")
plt.ylabel("Средний радиус")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# Этап 2. Разделение данных и подготовка
# ---------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nРазмер обучающей выборки:", X_train.shape)
print("Размер тестовой выборки:", X_test.shape)

# Для деревьев решений масштабирование признаков не требуется:
# разбиение строится по порогам отдельных признаков.
# Пропуски заполняются медианой внутри Pipeline.
preprocessor = SimpleImputer(strategy="median")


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
