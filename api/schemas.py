"""
Pydantic модели для валидации входных и выходных данных API.

Этот модуль определяет схемы данных для:
- Входных запросов на предсказание
- Выходных ответов с результатами
- Health check эндпоинта
- Информации о модели
"""

from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Optional
from datetime import datetime


class PredictionRequest(BaseModel):
    """
    Схема запроса на предсказание.

    Атрибуты:
        sepal_length: Длина чашелистика (см)
        sepal_width: Ширина чашелистика (см)
        petal_length: Длина лепестка (см)
        petal_width: Ширина лепестка (см)
    """
    sepal_length: float = Field(
        ...,
        description="Длина чашелистика в см",
        gt=0,
        lt=10,
        examples=[5.1]
    )
    sepal_width: float = Field(
        ...,
        description="Ширина чашелистика в см",
        gt=0,
        lt=10,
        examples=[3.5]
    )
    petal_length: float = Field(
        ...,
        description="Длина лепестка в см",
        gt=0,
        lt=10,
        examples=[1.4]
    )
    petal_width: float = Field(
        ...,
        description="Ширина лепестка в см",
        gt=0,
        lt=10,
        examples=[0.2]
    )

    @field_validator('sepal_length', 'sepal_width', 'petal_length', 'petal_width')
    @classmethod
    def check_positive(cls, v):
        """Проверка, что все значения положительные."""
        if v <= 0:
            raise ValueError('Значение должно быть положительным числом')
        return v

    def to_features_list(self) -> List[float]:
        """
        Преобразование в список признаков для модели.

        Returns:
            List[float]: Список значений в правильном порядке
        """
        return [
            self.sepal_length,
            self.sepal_width,
            self.petal_length,
            self.petal_width
        ]

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2
                }
            ]
        }
    }


class BatchPredictionRequest(BaseModel):
    """
    Схема для батч-предсказаний (множественных запросов).

    Атрибуты:
        samples: Список запросов на предсказание
    """
    samples: List[PredictionRequest] = Field(
        ...,
        description="Список образцов для предсказания",
        min_length=1,
        max_length=100
    )

    @field_validator('samples')
    @classmethod
    def check_batch_size(cls, v):
        """Проверка размера батча."""
        if len(v) > 100:
            raise ValueError('Максимальный размер батча: 100 образцов')
        return v


class ProbabilityInfo(BaseModel):
    """
    Информация о вероятностях классов.

    Атрибуты:
        Setosa: Вероятность класса Setosa
        Versicolor: Вероятность класса Versicolor
        Virginica: Вероятность класса Virginica
    """
    Setosa: float = Field(..., description="Вероятность класса Setosa", ge=0, le=1)
    Versicolor: float = Field(..., description="Вероятность класса Versicolor", ge=0, le=1)
    Virginica: float = Field(..., description="Вероятность класса Virginica", ge=0, le=1)


class InputFeatures(BaseModel):
    """
    Входные признаки в ответе.

    Атрибуты:
        sepal_length: Длина чашелистика
        sepal_width: Ширина чашелистика
        petal_length: Длина лепестка
        petal_width: Ширина лепестка
    """
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


class PredictionResponse(BaseModel):
    """
    Схема ответа с результатом предсказания.

    Атрибуты:
        prediction: Название предсказанного класса
        prediction_id: ID класса (0, 1, 2)
        confidence: Уверенность модели (0-1)
        probabilities: Вероятности всех классов
        input_features: Входные признаки (для проверки)
        timestamp: Временная метка предсказания
    """
    prediction: str = Field(
        ...,
        description="Название предсказанного класса цветка",
        examples=["Setosa"]
    )
    prediction_id: int = Field(
        ...,
        description="ID класса (0=Setosa, 1=Versicolor, 2=Virginica)",
        ge=0,
        le=2
    )
    confidence: float = Field(
        ...,
        description="Уверенность модели в предсказании (0-1)",
        ge=0,
        le=1
    )
    probabilities: ProbabilityInfo = Field(
        ...,
        description="Вероятности для каждого класса"
    )
    input_features: InputFeatures = Field(
        ...,
        description="Входные признаки (эхо для проверки)"
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="Временная метка предсказания (ISO 8601)"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "prediction": "Setosa",
                    "prediction_id": 0,
                    "confidence": 0.98,
                    "probabilities": {
                        "Setosa": 0.98,
                        "Versicolor": 0.01,
                        "Virginica": 0.01
                    },
                    "input_features": {
                        "sepal_length": 5.1,
                        "sepal_width": 3.5,
                        "petal_length": 1.4,
                        "petal_width": 0.2
                    },
                    "timestamp": "2024-01-15T10:30:45.123456"
                }
            ]
        }
    }


class BatchPredictionResponse(BaseModel):
    """
    Схема ответа для батч-предсказаний.

    Атрибуты:
        predictions: Список результатов предсказаний
        count: Количество обработанных образцов
        timestamp: Временная метка обработки батча
    """
    predictions: List[PredictionResponse]
    count: int = Field(..., description="Количество предсказаний в батче")
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="Временная метка обработки батча"
    )


class HealthResponse(BaseModel):
    """
    Схема ответа health check эндпоинта.

    Атрибуты:
        status: Статус сервиса
        model_loaded: Загружена ли модель
        timestamp: Временная метка проверки
        version: Версия API
    """
    status: str = Field(
        ...,
        description="Статус сервиса",
        examples=["healthy"]
    )
    model_loaded: bool = Field(
        ...,
        description="Загружена ли ML модель"
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="Временная метка проверки"
    )
    version: str = Field(
        default="1.0.0",
        description="Версия API"
    )


class ModelInfoResponse(BaseModel):
    """
    Схема ответа с информацией о модели.

    Атрибуты:
        model_type: Тип модели
        trained_at: Дата и время обучения
        sklearn_version: Версия scikit-learn
        feature_names: Список имён признаков
        target_names: Список имён классов
        n_features: Количество признаков
        n_classes: Количество классов
    """
    model_type: str = Field(..., description="Тип ML модели")
    trained_at: str = Field(..., description="Дата и время обучения модели")
    sklearn_version: str = Field(..., description="Версия scikit-learn")
    feature_names: List[str] = Field(..., description="Список имён признаков")
    target_names: List[str] = Field(..., description="Список имён классов")
    n_features: int = Field(..., description="Количество признаков")
    n_classes: int = Field(..., description="Количество классов")


class ErrorResponse(BaseModel):
    """
    Схема ответа при ошибке.

    Атрибуты:
        error: Тип ошибки
        message: Сообщение об ошибке
        detail: Детальная информация (опционально)
        timestamp: Временная метка ошибки
    """
    error: str = Field(..., description="Тип ошибки")
    message: str = Field(..., description="Сообщение об ошибке")
    detail: Optional[str] = Field(None, description="Детальная информация")
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="Временная метка ошибки"
    )
