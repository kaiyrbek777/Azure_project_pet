"""
Модульные тесты для ML модели и инференса.

Тесты проверяют:
- Обучение модели
- Сохранение и загрузку модели
- Валидацию входных данных
- Корректность предсказаний
- Обработку ошибок
"""

import pytest
import os
import sys
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Добавление пути к модулям проекта
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.train_model import load_data, train_model, save_model
from src.inference import ModelInference


class TestModelTraining:
    """Тесты для процесса обучения модели."""

    def test_load_data(self):
        """Тест загрузки датасета."""
        X_train, X_test, y_train, y_test = load_data()

        # Проверка размерности
        assert X_train.shape[0] > 0, "Обучающая выборка не должна быть пустой"
        assert X_test.shape[0] > 0, "Тестовая выборка не должна быть пустой"
        assert X_train.shape[1] == 4, "Должно быть 4 признака"

        # Проверка разделения 80/20
        total_samples = X_train.shape[0] + X_test.shape[0]
        assert total_samples == 150, "Всего должно быть 150 образцов Iris"
        assert X_train.shape[0] == 120, "Обучающая выборка должна содержать 120 образцов"
        assert X_test.shape[0] == 30, "Тестовая выборка должна содержать 30 образцов"

        # Проверка типов
        assert isinstance(X_train, np.ndarray), "X_train должен быть numpy array"
        assert isinstance(y_train, np.ndarray), "y_train должен быть numpy array"

    def test_train_model(self):
        """Тест обучения модели."""
        X_train, _, y_train, _ = load_data()
        model = train_model(X_train, y_train)

        # Проверка типа модели
        assert isinstance(model, RandomForestClassifier), "Модель должна быть RandomForestClassifier"

        # Проверка, что модель обучена
        assert hasattr(model, 'estimators_'), "Модель должна быть обучена"
        assert len(model.estimators_) == 100, "Должно быть 100 деревьев"

        # Проверка возможности предсказания
        predictions = model.predict(X_train[:5])
        assert len(predictions) == 5, "Должно быть 5 предсказаний"
        assert all(p in [0, 1, 2] for p in predictions), "Предсказания должны быть в диапазоне 0-2"

    def test_save_and_load_model(self, tmp_path):
        """Тест сохранения и загрузки модели."""
        # Обучение модели
        X_train, _, y_train, _ = load_data()
        model = train_model(X_train, y_train)

        # Сохранение
        model_path = tmp_path / "test_model.pkl"
        model_data = {
            'model': model,
            'trained_at': '2024-01-01T00:00:00',
            'model_type': 'RandomForestClassifier',
            'sklearn_version': '1.3.0',
            'feature_names': ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'],
            'target_names': ['Setosa', 'Versicolor', 'Virginica']
        }

        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)

        # Загрузка
        with open(model_path, 'rb') as f:
            loaded_data = pickle.load(f)

        # Проверки
        assert 'model' in loaded_data, "Должна быть загружена модель"
        assert isinstance(loaded_data['model'], RandomForestClassifier), "Должна быть загружена правильная модель"
        assert loaded_data['feature_names'] == model_data['feature_names'], "Имена признаков должны совпадать"


class TestModelInference:
    """Тесты для класса инференса."""

    @pytest.fixture(scope="class")
    def trained_model_path(self, tmp_path_factory):
        """Фикстура: создание и сохранение обученной модели."""
        # Обучение модели
        X_train, _, y_train, _ = load_data()
        model = train_model(X_train, y_train)

        # Сохранение
        tmp_dir = tmp_path_factory.mktemp("models")
        model_path = tmp_dir / "model.pkl"

        model_data = {
            'model': model,
            'trained_at': '2024-01-01T00:00:00',
            'model_type': 'RandomForestClassifier',
            'sklearn_version': '1.3.0',
            'feature_names': ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'],
            'target_names': ['Setosa', 'Versicolor', 'Virginica']
        }

        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)

        return str(model_path)

    def test_model_loading(self, trained_model_path):
        """Тест загрузки модели."""
        inference = ModelInference(model_path=trained_model_path)

        assert inference.model is not None, "Модель должна быть загружена"
        assert len(inference.feature_names) == 4, "Должно быть 4 признака"
        assert len(inference.target_names) == 3, "Должно быть 3 класса"

    def test_model_loading_file_not_found(self):
        """Тест обработки отсутствующего файла модели."""
        with pytest.raises(FileNotFoundError):
            ModelInference(model_path="/non/existent/path/model.pkl")

    def test_validate_input_correct(self, trained_model_path):
        """Тест валидации корректных входных данных."""
        inference = ModelInference(model_path=trained_model_path)

        # Корректные данные
        features = [5.1, 3.5, 1.4, 0.2]
        assert inference.validate_input(features) is True

    def test_validate_input_wrong_length(self, trained_model_path):
        """Тест валидации с неправильным количеством признаков."""
        inference = ModelInference(model_path=trained_model_path)

        # Слишком мало признаков
        with pytest.raises(ValueError, match="Ожидается 4 признаков"):
            inference.validate_input([5.1, 3.5, 1.4])

        # Слишком много признаков
        with pytest.raises(ValueError, match="Ожидается 4 признаков"):
            inference.validate_input([5.1, 3.5, 1.4, 0.2, 1.0])

    def test_validate_input_negative_values(self, trained_model_path):
        """Тест валидации с отрицательными значениями."""
        inference = ModelInference(model_path=trained_model_path)

        with pytest.raises(ValueError, match="положительными числами"):
            inference.validate_input([5.1, -3.5, 1.4, 0.2])

    def test_validate_input_nan_values(self, trained_model_path):
        """Тест валидации с NaN значениями."""
        inference = ModelInference(model_path=trained_model_path)

        with pytest.raises(ValueError, match="NaN или Inf"):
            inference.validate_input([5.1, float('nan'), 1.4, 0.2])

    def test_validate_input_non_numeric(self, trained_model_path):
        """Тест валидации с нечисловыми значениями."""
        inference = ModelInference(model_path=trained_model_path)

        with pytest.raises(ValueError, match="числовыми значениями"):
            inference.validate_input([5.1, "string", 1.4, 0.2])

    def test_predict_setosa(self, trained_model_path):
        """Тест предсказания класса Setosa."""
        inference = ModelInference(model_path=trained_model_path)

        # Типичный образец Setosa
        features = [5.1, 3.5, 1.4, 0.2]
        result = inference.predict(features)

        # Проверка структуры результата
        assert 'prediction' in result
        assert 'prediction_id' in result
        assert 'confidence' in result
        assert 'probabilities' in result
        assert 'input_features' in result

        # Проверка типов
        assert isinstance(result['prediction'], str)
        assert isinstance(result['prediction_id'], int)
        assert isinstance(result['confidence'], float)
        assert isinstance(result['probabilities'], dict)

        # Проверка диапазонов
        assert 0 <= result['prediction_id'] <= 2
        assert 0 <= result['confidence'] <= 1
        assert len(result['probabilities']) == 3

        # Для этого образца должен быть предсказан Setosa
        assert result['prediction'] == 'Setosa'

    def test_predict_versicolor(self, trained_model_path):
        """Тест предсказания класса Versicolor."""
        inference = ModelInference(model_path=trained_model_path)

        # Типичный образец Versicolor
        features = [6.2, 2.9, 4.3, 1.3]
        result = inference.predict(features)

        # Должен быть предсказан Versicolor или Virginica (похожи)
        assert result['prediction'] in ['Versicolor', 'Virginica']

    def test_predict_virginica(self, trained_model_path):
        """Тест предсказания класса Virginica."""
        inference = ModelInference(model_path=trained_model_path)

        # Типичный образец Virginica
        features = [7.2, 3.0, 5.8, 1.6]
        result = inference.predict(features)

        # Должен быть предсказан Virginica
        assert result['prediction'] == 'Virginica'

    def test_predict_probabilities_sum(self, trained_model_path):
        """Тест, что сумма вероятностей равна 1."""
        inference = ModelInference(model_path=trained_model_path)

        features = [5.1, 3.5, 1.4, 0.2]
        result = inference.predict(features)

        probabilities = result['probabilities']
        prob_sum = sum(probabilities.values())

        # Сумма вероятностей должна быть близка к 1 (с учетом погрешности)
        assert abs(prob_sum - 1.0) < 1e-6, f"Сумма вероятностей должна быть 1, получено {prob_sum}"

    def test_predict_batch(self, trained_model_path):
        """Тест батч-предсказаний."""
        inference = ModelInference(model_path=trained_model_path)

        features_list = [
            [5.1, 3.5, 1.4, 0.2],  # Setosa
            [6.2, 2.9, 4.3, 1.3],  # Versicolor
            [7.2, 3.0, 5.8, 1.6]   # Virginica
        ]

        results = inference.predict_batch(features_list)

        # Проверка количества результатов
        assert len(results) == 3, "Должно быть 3 результата"

        # Проверка структуры каждого результата
        for result in results:
            assert 'prediction' in result
            assert 'confidence' in result

    def test_get_model_info(self, trained_model_path):
        """Тест получения информации о модели."""
        inference = ModelInference(model_path=trained_model_path)

        info = inference.get_model_info()

        # Проверка наличия ключей
        assert 'model_type' in info
        assert 'trained_at' in info
        assert 'feature_names' in info
        assert 'target_names' in info
        assert 'n_features' in info
        assert 'n_classes' in info

        # Проверка значений
        assert info['model_type'] == 'RandomForestClassifier'
        assert info['n_features'] == 4
        assert info['n_classes'] == 3
        assert len(info['feature_names']) == 4
        assert len(info['target_names']) == 3


class TestModelAccuracy:
    """Тесты для проверки качества модели."""

    def test_model_accuracy_threshold(self):
        """Тест, что accuracy модели выше порогового значения."""
        from sklearn.metrics import accuracy_score

        # Обучение модели
        X_train, X_test, y_train, y_test = load_data()
        model = train_model(X_train, y_train)

        # Предсказания
        y_pred = model.predict(X_test)

        # Проверка accuracy
        accuracy = accuracy_score(y_test, y_pred)
        assert accuracy >= 0.90, f"Accuracy должен быть >= 0.90, получено {accuracy:.4f}"

    def test_model_predicts_all_classes(self):
        """Тест, что модель может предсказать все классы."""
        X_train, X_test, y_train, y_test = load_data()
        model = train_model(X_train, y_train)

        # Предсказания на всём датасете
        all_X = np.vstack([X_train, X_test])
        predictions = model.predict(all_X)

        # Проверка, что предсказаны все 3 класса
        unique_predictions = set(predictions)
        assert unique_predictions == {0, 1, 2}, "Модель должна предсказывать все 3 класса"


if __name__ == "__main__":
    # Запуск тестов
    pytest.main([__file__, "-v", "--tb=short"])
