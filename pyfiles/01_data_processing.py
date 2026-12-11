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
