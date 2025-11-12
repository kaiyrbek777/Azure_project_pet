"""
Интеграционные тесты для FastAPI приложения.

Тесты проверяют:
- Все endpoints API
- Обработку корректных и некорректных данных
- Коды ответов HTTP
- Структуру ответов
- Health check
"""

import pytest
import sys
import os
from fastapi.testclient import TestClient

# Добавление пути к модулям проекта
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from api.main import app

# Создание тестового клиента
client = TestClient(app)


class TestRootEndpoint:
    """Тесты для корневого endpoint."""

    def test_root_endpoint(self):
        """Тест корневого endpoint."""
        response = client.get("/")

        assert response.status_code == 200
        data = response.json()

        # Проверка структуры ответа
        assert "message" in data
        assert "version" in data
        assert "status" in data
        assert "documentation" in data
        assert "endpoints" in data

        # Проверка значений
        assert data["status"] == "running"
        assert data["version"] == "1.0.0"


class TestHealthEndpoint:
    """Тесты для health check endpoint."""

    def test_health_check(self):
        """Тест health check endpoint."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()

        # Проверка структуры
        assert "status" in data
        assert "model_loaded" in data
        assert "timestamp" in data
        assert "version" in data

        # Проверка типов
        assert isinstance(data["status"], str)
        assert isinstance(data["model_loaded"], bool)
        assert data["version"] == "1.0.0"

        # Статус должен быть healthy или degraded
        assert data["status"] in ["healthy", "degraded"]


class TestModelInfoEndpoint:
    """Тесты для endpoint информации о модели."""

    def test_model_info_success(self):
        """Тест получения информации о модели (если модель загружена)."""
        response = client.get("/model/info")

        # Если модель загружена, должен вернуться 200
        # Если нет - 503
        if response.status_code == 200:
            data = response.json()

            # Проверка структуры
            assert "model_type" in data
            assert "trained_at" in data
            assert "feature_names" in data
            assert "target_names" in data
            assert "n_features" in data
            assert "n_classes" in data

            # Проверка значений
            assert data["n_features"] == 4
            assert data["n_classes"] == 3
            assert len(data["feature_names"]) == 4
            assert len(data["target_names"]) == 3

        elif response.status_code == 503:
            # Модель не загружена - это нормально для некоторых сценариев
            data = response.json()
            assert "detail" in data

        else:
            pytest.fail(f"Неожиданный код ответа: {response.status_code}")


class TestPredictEndpoint:
    """Тесты для endpoint предсказаний."""

    def test_predict_valid_setosa(self):
        """Тест предсказания с валидными данными (Setosa)."""
        payload = {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        }

        response = client.post("/predict", json=payload)

        # Проверка кода ответа
        if response.status_code == 200:
            data = response.json()

            # Проверка структуры
            assert "prediction" in data
            assert "prediction_id" in data
            assert "confidence" in data
            assert "probabilities" in data
            assert "input_features" in data
            assert "timestamp" in data

            # Проверка типов
            assert isinstance(data["prediction"], str)
            assert isinstance(data["prediction_id"], int)
            assert isinstance(data["confidence"], float)
            assert isinstance(data["probabilities"], dict)

            # Проверка диапазонов
            assert 0 <= data["prediction_id"] <= 2
            assert 0 <= data["confidence"] <= 1

            # Для этих данных должен быть Setosa
            assert data["prediction"] == "Setosa"

            # Проверка вероятностей
            assert "Setosa" in data["probabilities"]
            assert "Versicolor" in data["probabilities"]
            assert "Virginica" in data["probabilities"]

            # Сумма вероятностей должна быть ~1
            prob_sum = sum(data["probabilities"].values())
            assert abs(prob_sum - 1.0) < 0.01

        elif response.status_code == 503:
            # Модель не загружена
            pass

    def test_predict_valid_versicolor(self):
        """Тест предсказания с валидными данными (Versicolor)."""
        payload = {
            "sepal_length": 6.2,
            "sepal_width": 2.9,
            "petal_length": 4.3,
            "petal_width": 1.3
        }

        response = client.post("/predict", json=payload)

        if response.status_code == 200:
            data = response.json()
            # Должен быть Versicolor или Virginica (похожи)
            assert data["prediction"] in ["Versicolor", "Virginica"]

    def test_predict_valid_virginica(self):
        """Тест предсказания с валидными данными (Virginica)."""
        payload = {
            "sepal_length": 7.2,
            "sepal_width": 3.0,
            "petal_length": 5.8,
            "petal_width": 1.6
        }

        response = client.post("/predict", json=payload)

        if response.status_code == 200:
            data = response.json()
            assert data["prediction"] == "Virginica"

    def test_predict_missing_field(self):
        """Тест с отсутствующим полем."""
        payload = {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4
            # petal_width отсутствует
        }

        response = client.post("/predict", json=payload)

        # Должна быть ошибка валидации
        assert response.status_code == 422

    def test_predict_negative_value(self):
        """Тест с отрицательным значением."""
        payload = {
            "sepal_length": -5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        }

        response = client.post("/predict", json=payload)

        # Должна быть ошибка валидации
        assert response.status_code == 422

    def test_predict_invalid_type(self):
        """Тест с неправильным типом данных."""
        payload = {
            "sepal_length": "not_a_number",
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        }

        response = client.post("/predict", json=payload)

        # Должна быть ошибка валидации
        assert response.status_code == 422

    def test_predict_out_of_range(self):
        """Тест с значением вне допустимого диапазона."""
        payload = {
            "sepal_length": 100.0,  # Слишком большое значение
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        }

        response = client.post("/predict", json=payload)

        # Должна быть ошибка валидации (gt=0, lt=10)
        assert response.status_code == 422

    def test_predict_empty_body(self):
        """Тест с пустым телом запроса."""
        response = client.post("/predict", json={})

        # Должна быть ошибка валидации
        assert response.status_code == 422


class TestBatchPredictEndpoint:
    """Тесты для endpoint батч-предсказаний."""

    def test_batch_predict_valid(self):
        """Тест батч-предсказания с валидными данными."""
        payload = {
            "samples": [
                {
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                },
                {
                    "sepal_length": 6.2,
                    "sepal_width": 2.9,
                    "petal_length": 4.3,
                    "petal_width": 1.3
                },
                {
                    "sepal_length": 7.2,
                    "sepal_width": 3.0,
                    "petal_length": 5.8,
                    "petal_width": 1.6
                }
            ]
        }

        response = client.post("/predict/batch", json=payload)

        if response.status_code == 200:
            data = response.json()

            # Проверка структуры
            assert "predictions" in data
            assert "count" in data
            assert "timestamp" in data

            # Проверка количества
            assert data["count"] == 3
            assert len(data["predictions"]) == 3

            # Проверка каждого предсказания
            for prediction in data["predictions"]:
                assert "prediction" in prediction
                assert "prediction_id" in prediction
                assert "confidence" in prediction
                assert "probabilities" in prediction

        elif response.status_code == 503:
            # Модель не загружена
            pass

    def test_batch_predict_single_sample(self):
        """Тест батч-предсказания с одним образцом."""
        payload = {
            "samples": [
                {
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                }
            ]
        }

        response = client.post("/predict/batch", json=payload)

        if response.status_code == 200:
            data = response.json()
            assert data["count"] == 1
            assert len(data["predictions"]) == 1

    def test_batch_predict_empty_list(self):
        """Тест батч-предсказания с пустым списком."""
        payload = {
            "samples": []
        }

        response = client.post("/predict/batch", json=payload)

        # Должна быть ошибка валидации (min_length=1)
        assert response.status_code == 422

    def test_batch_predict_too_many_samples(self):
        """Тест батч-предсказания с слишком большим количеством образцов."""
        # Создание 101 образца (больше максимума в 100)
        sample = {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        }

        payload = {
            "samples": [sample] * 101
        }

        response = client.post("/predict/batch", json=payload)

        # Должна быть ошибка валидации
        assert response.status_code == 422


class TestDocumentation:
    """Тесты для документации API."""

    def test_openapi_schema(self):
        """Тест доступности OpenAPI схемы."""
        response = client.get("/openapi.json")
        assert response.status_code == 200

        schema = response.json()
        assert "info" in schema
        assert "paths" in schema

        # Проверка наличия endpoints
        assert "/predict" in schema["paths"]
        assert "/predict/batch" in schema["paths"]
        assert "/health" in schema["paths"]
        assert "/model/info" in schema["paths"]

    def test_swagger_docs(self):
        """Тест доступности Swagger документации."""
        response = client.get("/docs")
        assert response.status_code == 200

    def test_redoc_docs(self):
        """Тест доступности ReDoc документации."""
        response = client.get("/redoc")
        assert response.status_code == 200


class TestCORS:
    """Тесты для CORS middleware."""

    def test_cors_headers(self):
        """Тест наличия CORS заголовков."""
        response = client.options("/predict")

        # Проверка CORS заголовков
        assert "access-control-allow-origin" in response.headers


if __name__ == "__main__":
    # Запуск тестов
    pytest.main([__file__, "-v", "--tb=short"])
