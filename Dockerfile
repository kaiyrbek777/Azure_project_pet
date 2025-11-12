# ============================================================================
# MULTI-STAGE DOCKERFILE ДЛЯ ML API
# ============================================================================
# Этот Dockerfile создает оптимизированный образ для production развертывания
# ML модели через FastAPI. Использует multi-stage build для минимизации размера.
# ============================================================================

# ----------------------------------------------------------------------------
# STAGE 1: Builder
# ----------------------------------------------------------------------------
# Используем Python slim образ для установки зависимостей
FROM python:3.11-slim as builder

# Метаданные
LABEL maintainer="ML Engineering Team <ml-team@example.com>"
LABEL description="ML Model Inference API"
LABEL version="1.0.0"

# Установка системных зависимостей для компиляции Python пакетов
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    make \
    && rm -rf /var/lib/apt/lists/*

# Создание директории для pip packages
WORKDIR /install

# Копирование requirements.txt
COPY requirements.txt .

# Установка Python зависимостей в отдельную директорию
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt

# ----------------------------------------------------------------------------
# STAGE 2: Runtime
# ----------------------------------------------------------------------------
# Финальный образ без build-time зависимостей
FROM python:3.11-slim

# Установка runtime системных зависимостей
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Создание non-root пользователя для безопасности
RUN groupadd -r mluser && useradd -r -g mluser mluser

# Установка рабочей директории
WORKDIR /app

# Копирование установленных Python пакетов из builder stage
COPY --from=builder /install /usr/local

# Копирование кода приложения
COPY --chown=mluser:mluser src/ /app/src/
COPY --chown=mluser:mluser api/ /app/api/

# Создание директории для логов
RUN mkdir -p /app/logs && chown -R mluser:mluser /app/logs

# Переключение на non-root пользователя
USER mluser

# Переменные окружения
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    PORT=8000

# Expose порта
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Команда запуска приложения
# Используем uvicorn с оптимальными настройками для production
CMD ["uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "4", \
     "--log-level", "info", \
     "--access-log", \
     "--no-server-header"]

# ============================================================================
# ИНСТРУКЦИИ ПО ИСПОЛЬЗОВАНИЮ
# ============================================================================
#
# Сборка образа:
#   docker build -t ml-api:latest .
#
# Запуск контейнера:
#   docker run -p 8000:8000 ml-api:latest
#
# Запуск с volume для модели:
#   docker run -p 8000:8000 -v $(pwd)/src:/app/src ml-api:latest
#
# Запуск с переменными окружения:
#   docker run -p 8000:8000 --env-file .env ml-api:latest
#
# ============================================================================
