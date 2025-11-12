"""
Модуль для инференса (предсказаний) с использованием обученной модели.

Этот модуль предоставляет класс ModelInference для:
- Загрузки сохраненной модели
- Валидации входных данных
- Выполнения предсказаний
- Получения вероятностей классов
"""

import pickle
import os
import numpy as np
from typing import List, Dict, Union
from datetime import datetime


class ModelInference:
    """
    Класс для работы с обученной ML моделью.

    Attributes:
        model: Загруженная модель sklearn
        model_metadata: Метаданные модели (дата обучения, версия и т.д.)
        feature_names: Имена признаков
        target_names: Имена классов
    """

    def __init__(self, model_path: str = None):
        """
        Инициализация класса инференса.

        Args:
            model_path: Путь к файлу модели. Если None, использует model.pkl из той же директории.
        """
        if model_path is None:
            # Автоматическое определение пути к model.pkl
            current_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(current_dir, 'model.pkl')

        self.model_path = model_path
        self.model = None
        self.model_metadata = {}
        self.feature_names = []
        self.target_names = []

        # Загрузка модели при инициализации
        self._load_model()

    def _load_model(self):
        """
        Загрузка модели из pickle файла.

        Raises:
            FileNotFoundError: Если файл модели не найден
            Exception: При ошибке загрузки модели
        """
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"❌ Модель не найдена по пути: {self.model_path}\n"
                f"Пожалуйста, сначала обучите модель, запустив: python src/train_model.py"
            )

        try:
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)

            # Извлечение модели и метаданных
            if isinstance(model_data, dict):
                self.model = model_data.get('model')
                self.model_metadata = {
                    'trained_at': model_data.get('trained_at', 'Unknown'),
                    'model_type': model_data.get('model_type', 'Unknown'),
                    'sklearn_version': model_data.get('sklearn_version', 'Unknown')
                }
                self.feature_names = model_data.get('feature_names', [])
                self.target_names = model_data.get('target_names', [])
            else:
                # Старый формат (только модель без метаданных)
                self.model = model_data
                self.feature_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
                self.target_names = ['Setosa', 'Versicolor', 'Virginica']

            print(f"✅ Модель загружена: {self.model_metadata.get('model_type', 'Model')}")
            print(f"📅 Дата обучения: {self.model_metadata.get('trained_at', 'Unknown')}")

        except Exception as e:
            raise Exception(f"❌ Ошибка при загрузке модели: {str(e)}")

    def validate_input(self, features: List[float]) -> bool:
        """
        Валидация входных данных.

        Args:
            features: Список признаков для предсказания

        Returns:
            bool: True если валидация прошла успешно

        Raises:
            ValueError: При некорректных входных данных
        """
        # Проверка количества признаков
        expected_features = len(self.feature_names)
        if len(features) != expected_features:
            raise ValueError(
                f"❌ Ожидается {expected_features} признаков, получено {len(features)}. "
                f"Требуемые признаки: {', '.join(self.feature_names)}"
            )

        # Проверка типов данных
        try:
            features_array = np.array(features, dtype=float)
        except (ValueError, TypeError):
            raise ValueError("❌ Все признаки должны быть числовыми значениями")

        # Проверка на NaN и Inf
        if np.any(np.isnan(features_array)) or np.any(np.isinf(features_array)):
            raise ValueError("❌ Признаки не должны содержать NaN или Inf значения")

        # Проверка на отрицательные значения (для датасета Iris все признаки положительные)
        if np.any(features_array < 0):
            raise ValueError("❌ Все признаки должны быть положительными числами")

        return True

    def predict(self, features: List[float]) -> Dict[str, Union[str, int, float]]:
        """
        Выполнение предсказания для одного набора признаков.

        Args:
            features: Список значений признаков [sepal_length, sepal_width, petal_length, petal_width]

        Returns:
            Dict с результатами предсказания:
                - prediction: Название предсказанного класса
                - prediction_id: ID класса (0, 1, 2)
                - confidence: Уверенность модели (вероятность предсказанного класса)
                - probabilities: Словарь вероятностей для всех классов
        """
        # Валидация
        self.validate_input(features)

        # Преобразование в numpy array нужной формы
        features_array = np.array(features).reshape(1, -1)

        # Предсказание класса
        prediction_id = int(self.model.predict(features_array)[0])
        prediction_name = self.target_names[prediction_id]

        # Получение вероятностей
        probabilities = self.model.predict_proba(features_array)[0]

        # Формирование результата
        result = {
            'prediction': prediction_name,
            'prediction_id': prediction_id,
            'confidence': float(probabilities[prediction_id]),
            'probabilities': {
                name: float(prob)
                for name, prob in zip(self.target_names, probabilities)
            },
            'input_features': {
                name: float(value)
                for name, value in zip(self.feature_names, features)
            }
        }

        return result

    def predict_batch(self, features_list: List[List[float]]) -> List[Dict]:
        """
        Выполнение предсказаний для батча данных.

        Args:
            features_list: Список списков признаков

        Returns:
            List[Dict]: Список результатов предсказаний
        """
        results = []
        for features in features_list:
            try:
                result = self.predict(features)
                results.append(result)
            except ValueError as e:
                results.append({
                    'error': str(e),
                    'input_features': features
                })

        return results

    def get_model_info(self) -> Dict:
        """
        Получение информации о модели.

        Returns:
            Dict с метаданными модели
        """
        return {
            'model_type': self.model_metadata.get('model_type', 'Unknown'),
            'trained_at': self.model_metadata.get('trained_at', 'Unknown'),
            'sklearn_version': self.model_metadata.get('sklearn_version', 'Unknown'),
            'feature_names': self.feature_names,
            'target_names': self.target_names,
            'n_features': len(self.feature_names),
            'n_classes': len(self.target_names)
        }


# Пример использования
if __name__ == "__main__":
    print("=" * 60)
    print("🔮 ТЕСТИРОВАНИЕ INFERENCE МОДУЛЯ")
    print("=" * 60)

    try:
        # Инициализация
        inference = ModelInference()

        # Информация о модели
        print("\n📋 Информация о модели:")
        model_info = inference.get_model_info()
        for key, value in model_info.items():
            print(f"  {key}: {value}")

        # Тестовые примеры (взяты из датасета Iris)
        test_samples = [
            {
                'name': 'Setosa Example',
                'features': [5.1, 3.5, 1.4, 0.2]
            },
            {
                'name': 'Versicolor Example',
                'features': [6.2, 2.9, 4.3, 1.3]
            },
            {
                'name': 'Virginica Example',
                'features': [7.2, 3.0, 5.8, 1.6]
            }
        ]

        # Предсказания
        print("\n" + "=" * 60)
        print("🎯 ПРЕДСКАЗАНИЯ")
        print("=" * 60)

        for sample in test_samples:
            print(f"\n🌸 {sample['name']}:")
            print(f"  Входные признаки: {sample['features']}")

            result = inference.predict(sample['features'])

            print(f"  ✅ Предсказание: {result['prediction']}")
            print(f"  📊 Уверенность: {result['confidence']:.4f}")
            print(f"  📈 Вероятности:")
            for class_name, prob in result['probabilities'].items():
                print(f"     - {class_name}: {prob:.4f}")

        print("\n" + "=" * 60)
        print("✨ ТЕСТИРОВАНИЕ ЗАВЕРШЕНО УСПЕШНО!")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
