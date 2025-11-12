"""
Модуль для обучения ML модели.

Этот скрипт:
1. Загружает датасет Iris
2. Обучает RandomForestClassifier
3. Сохраняет модель в формате pickle
4. Выводит метрики качества
"""

import pickle
import os
from datetime import datetime
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np


def load_data():
    """
    Загрузка датасета Iris.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    print("📊 Загрузка датасета Iris...")
    iris = load_iris()
    X, y = iris.data, iris.target

    # Разделение на train/test в пропорции 80/20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"✅ Данные загружены: {X_train.shape[0]} train samples, {X_test.shape[0]} test samples")
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """
    Обучение RandomForestClassifier.

    Args:
        X_train: Обучающая выборка признаков
        y_train: Обучающая выборка меток

    Returns:
        RandomForestClassifier: Обученная модель
    """
    print("\n🔨 Обучение модели RandomForestClassifier...")

    # Конфигурация модели
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
        n_jobs=-1
    )

    # Обучение
    model.fit(X_train, y_train)

    print("✅ Модель обучена!")
    return model


def evaluate_model(model, X_test, y_test):
    """
    Оценка качества модели.

    Args:
        model: Обученная модель
        X_test: Тестовая выборка признаков
        y_test: Тестовая выборка меток
    """
    print("\n📈 Оценка качества модели...")

    # Предсказания
    y_pred = model.predict(X_test)

    # Метрики
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n🎯 Accuracy: {accuracy:.4f}")

    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Setosa', 'Versicolor', 'Virginica']))

    print("\n🔢 Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Feature importance
    print("\n🌟 Feature Importance:")
    feature_names = ['sepal length', 'sepal width', 'petal length', 'petal width']
    importances = model.feature_importances_
    for name, importance in zip(feature_names, importances):
        print(f"  {name}: {importance:.4f}")


def save_model(model, filename='model.pkl'):
    """
    Сохранение модели в файл.

    Args:
        model: Обученная модель
        filename: Имя файла для сохранения
    """
    # Определение пути сохранения
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, filename)

    print(f"\n💾 Сохранение модели в {model_path}...")

    # Сохранение с метаданными
    model_data = {
        'model': model,
        'trained_at': datetime.now().isoformat(),
        'model_type': 'RandomForestClassifier',
        'sklearn_version': '1.3.0',
        'feature_names': ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'],
        'target_names': ['Setosa', 'Versicolor', 'Virginica']
    }

    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)

    # Проверка размера файла
    file_size = os.path.getsize(model_path) / 1024  # в KB
    print(f"✅ Модель сохранена! Размер файла: {file_size:.2f} KB")


def main():
    """
    Основная функция для запуска всего пайплайна обучения.
    """
    print("=" * 60)
    print("🚀 ЗАПУСК ОБУЧЕНИЯ ML МОДЕЛИ")
    print("=" * 60)

    # 1. Загрузка данных
    X_train, X_test, y_train, y_test = load_data()

    # 2. Обучение модели
    model = train_model(X_train, y_train)

    # 3. Оценка качества
    evaluate_model(model, X_test, y_test)

    # 4. Сохранение модели
    save_model(model)

    print("\n" + "=" * 60)
    print("✨ ОБУЧЕНИЕ ЗАВЕРШЕНО УСПЕШНО!")
    print("=" * 60)


if __name__ == "__main__":
    main()
