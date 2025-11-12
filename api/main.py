"""
FastAPI приложение для ML инференса.

Это приложение предоставляет REST API для:
- Предсказаний классов цветов Iris
- Health check
- Информации о модели
- Батч-предсказаний

Endpoints:
    GET  /           - Корневой endpoint с документацией
    GET  /health     - Health check
    GET  /model/info - Информация о модели
    POST /predict    - Единичное предсказание
    POST /predict/batch - Батч-предсказание
"""

import sys
import os
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Добавление пути к модулю src
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.inference import ModelInference
from api.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    ErrorResponse,
    ProbabilityInfo,
    InputFeatures
)

# Глобальная переменная для хранения инференс объекта
model_inference = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle manager для FastAPI приложения.
    Загружает модель при старте и освобождает ресурсы при остановке.
    """
    global model_inference

    # Startup
    print("=" * 60)
    print("🚀 ЗАПУСК ML API СЕРВИСА")
    print("=" * 60)

    try:
        # Загрузка модели
        model_path = os.path.join(
            os.path.dirname(__file__),
            '..',
            'src',
            'model.pkl'
        )
        model_inference = ModelInference(model_path=model_path)
        print("✅ Модель успешно загружена и готова к работе!")

    except FileNotFoundError as e:
        print(f"⚠️  ВНИМАНИЕ: {e}")
        print("⚠️  API запущен, но модель не загружена.")
        print("⚠️  Запустите: python src/train_model.py для обучения модели.")
        model_inference = None

    except Exception as e:
        print(f"❌ Ошибка при загрузке модели: {e}")
        model_inference = None

    print("=" * 60)
    print("🌐 API доступен по адресу: http://localhost:8000")
    print("📚 Документация: http://localhost:8000/docs")
    print("=" * 60)

    yield

    # Shutdown
    print("\n🛑 Остановка ML API сервиса...")
    print("✅ Сервис остановлен успешно.")


# Создание FastAPI приложения
app = FastAPI(
    title="ML Model Inference API",
    description="""
    🌸 **API для предсказания видов цветов Iris**

    Этот API использует обученную модель RandomForestClassifier для классификации цветов Iris
    на основе четырёх признаков: длины и ширины чашелистика и лепестка.

    ## Возможности:
    - 🎯 Единичные предсказания
    - 📦 Батч-предсказания (до 100 образцов)
    - 💊 Health check
    - ℹ️ Информация о модели

    ## Классы:
    - **Setosa** (ID: 0)
    - **Versicolor** (ID: 1)
    - **Virginica** (ID: 2)
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    contact={
        "name": "ML Engineering Team",
        "email": "ml-team@example.com"
    }
)

# CORS middleware для поддержки кросс-доменных запросов
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # В продакшене указать конкретные домены
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get(
    "/",
    summary="Корневой endpoint",
    description="Возвращает информацию об API и ссылки на документацию",
    tags=["General"]
)
async def root():
    """
    Корневой endpoint с основной информацией об API.

    Returns:
        Dict с приветствием и ссылками
    """
    return {
        "message": "🌸 ML Model Inference API",
        "version": "1.0.0",
        "status": "running",
        "documentation": {
            "swagger": "/docs",
            "redoc": "/redoc"
        },
        "endpoints": {
            "health": "/health",
            "model_info": "/model/info",
            "predict": "/predict",
            "batch_predict": "/predict/batch"
        },
        "timestamp": datetime.now().isoformat()
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Проверка состояния сервиса и доступности модели",
    tags=["Health"]
)
async def health_check():
    """
    Health check endpoint для мониторинга.

    Returns:
        HealthResponse: Статус сервиса и модели
    """
    return HealthResponse(
        status="healthy" if model_inference is not None else "degraded",
        model_loaded=model_inference is not None,
        timestamp=datetime.now().isoformat(),
        version="1.0.0"
    )


@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    summary="Информация о модели",
    description="Получить метаданные и параметры обученной модели",
    tags=["Model"],
    responses={
        503: {
            "model": ErrorResponse,
            "description": "Модель не загружена"
        }
    }
)
async def get_model_info():
    """
    Получение информации о загруженной модели.

    Returns:
        ModelInfoResponse: Метаданные модели

    Raises:
        HTTPException: Если модель не загружена
    """
    if model_inference is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Модель не загружена. Выполните обучение модели: python src/train_model.py"
        )

    model_info = model_inference.get_model_info()
    return ModelInfoResponse(**model_info)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Предсказание класса",
    description="Выполнить предсказание для одного образца",
    tags=["Prediction"],
    responses={
        200: {
            "description": "Успешное предсказание",
            "model": PredictionResponse
        },
        400: {
            "model": ErrorResponse,
            "description": "Некорректные входные данные"
        },
        503: {
            "model": ErrorResponse,
            "description": "Модель не загружена"
        }
    }
)
async def predict(request: PredictionRequest):
    """
    Выполнение предсказания для одного образца.

    Args:
        request: PredictionRequest с признаками цветка

    Returns:
        PredictionResponse: Результат предсказания с вероятностями

    Raises:
        HTTPException: При ошибке валидации или отсутствии модели
    """
    # Проверка загрузки модели
    if model_inference is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Модель не загружена. Выполните обучение модели: python src/train_model.py"
        )

    try:
        # Преобразование запроса в список признаков
        features = request.to_features_list()

        # Выполнение предсказания
        result = model_inference.predict(features)

        # Формирование ответа
        response = PredictionResponse(
            prediction=result['prediction'],
            prediction_id=result['prediction_id'],
            confidence=result['confidence'],
            probabilities=ProbabilityInfo(**result['probabilities']),
            input_features=InputFeatures(
                sepal_length=request.sepal_length,
                sepal_width=request.sepal_width,
                petal_length=request.petal_length,
                petal_width=request.petal_width
            )
        )

        return response

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Внутренняя ошибка сервера: {str(e)}"
        )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    summary="Батч-предсказания",
    description="Выполнить предсказания для нескольких образцов (до 100)",
    tags=["Prediction"],
    responses={
        200: {
            "description": "Успешные предсказания",
            "model": BatchPredictionResponse
        },
        400: {
            "model": ErrorResponse,
            "description": "Некорректные входные данные"
        },
        503: {
            "model": ErrorResponse,
            "description": "Модель не загружена"
        }
    }
)
async def predict_batch(request: BatchPredictionRequest):
    """
    Выполнение предсказаний для батча образцов.

    Args:
        request: BatchPredictionRequest со списком образцов

    Returns:
        BatchPredictionResponse: Список результатов предсказаний

    Raises:
        HTTPException: При ошибке валидации или отсутствии модели
    """
    # Проверка загрузки модели
    if model_inference is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Модель не загружена. Выполните обучение модели: python src/train_model.py"
        )

    try:
        predictions = []

        # Обработка каждого образца
        for sample in request.samples:
            features = sample.to_features_list()
            result = model_inference.predict(features)

            prediction = PredictionResponse(
                prediction=result['prediction'],
                prediction_id=result['prediction_id'],
                confidence=result['confidence'],
                probabilities=ProbabilityInfo(**result['probabilities']),
                input_features=InputFeatures(
                    sepal_length=sample.sepal_length,
                    sepal_width=sample.sepal_width,
                    petal_length=sample.petal_length,
                    petal_width=sample.petal_width
                )
            )
            predictions.append(prediction)

        # Формирование ответа
        response = BatchPredictionResponse(
            predictions=predictions,
            count=len(predictions),
            timestamp=datetime.now().isoformat()
        )

        return response

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Внутренняя ошибка сервера: {str(e)}"
        )


# Exception handler для всех необработанных исключений
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """
    Глобальный обработчик исключений.
    """
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "InternalServerError",
            "message": "Произошла внутренняя ошибка сервера",
            "detail": str(exc),
            "timestamp": datetime.now().isoformat()
        }
    )


# ============================================================================
# ЗАПУСК ПРИЛОЖЕНИЯ
# ============================================================================

if __name__ == "__main__":
    # Запуск через uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Auto-reload в режиме разработки
        log_level="info"
    )
