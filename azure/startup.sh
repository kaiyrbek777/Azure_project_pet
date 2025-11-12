#!/bin/bash

# ============================================================================
# STARTUP SCRIPT FOR AZURE APP SERVICE
# ============================================================================
# Этот скрипт выполняется при запуске контейнера в Azure App Service
# ============================================================================

set -e  # Выход при любой ошибке

echo "============================================================================"
echo "🚀 STARTING ML API SERVICE IN AZURE"
echo "============================================================================"

# ----------------------------------------------------------------------------
# 1. Вывод информации о среде
# ----------------------------------------------------------------------------
echo ""
echo "📋 Environment Information:"
echo "   - Python version: $(python --version)"
echo "   - Working directory: $(pwd)"
echo "   - User: $(whoami)"
echo "   - Date: $(date)"

# ----------------------------------------------------------------------------
# 2. Проверка наличия модели
# ----------------------------------------------------------------------------
echo ""
echo "🔍 Checking for ML model..."

if [ -f "/app/src/model.pkl" ]; then
    echo "   ✅ Model found at /app/src/model.pkl"
    MODEL_SIZE=$(du -h /app/src/model.pkl | cut -f1)
    echo "   📦 Model size: $MODEL_SIZE"
else
    echo "   ⚠️  Model not found! Training model..."
    cd /app
    python src/train_model.py

    if [ -f "/app/src/model.pkl" ]; then
        echo "   ✅ Model trained successfully"
    else
        echo "   ❌ Failed to train model"
        exit 1
    fi
fi

# ----------------------------------------------------------------------------
# 3. Проверка зависимостей
# ----------------------------------------------------------------------------
echo ""
echo "📦 Checking Python dependencies..."
python -c "import fastapi, uvicorn, sklearn, numpy" && \
    echo "   ✅ All required packages are installed" || \
    echo "   ❌ Some packages are missing"

# ----------------------------------------------------------------------------
# 4. Установка переменных окружения
# ----------------------------------------------------------------------------
echo ""
echo "⚙️  Setting up environment variables..."

# Порт (Azure устанавливает через WEBSITES_PORT)
export PORT="${WEBSITES_PORT:-8000}"
echo "   - PORT: $PORT"

# Количество workers (оптимизация для Azure)
export WORKERS="${WORKERS:-2}"
echo "   - WORKERS: $WORKERS"

# Уровень логирования
export LOG_LEVEL="${LOG_LEVEL:-info}"
echo "   - LOG_LEVEL: $LOG_LEVEL"

# Python оптимизации
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

# ----------------------------------------------------------------------------
# 5. Проверка здоровья перед стартом
# ----------------------------------------------------------------------------
echo ""
echo "🏥 Pre-start health check..."

# Проверка доступности директорий
if [ -d "/app/src" ] && [ -d "/app/api" ]; then
    echo "   ✅ Application directories are accessible"
else
    echo "   ❌ Application directories not found"
    exit 1
fi

# ----------------------------------------------------------------------------
# 6. Запуск приложения
# ----------------------------------------------------------------------------
echo ""
echo "============================================================================"
echo "🌐 STARTING UVICORN SERVER"
echo "============================================================================"
echo "   - Host: 0.0.0.0"
echo "   - Port: $PORT"
echo "   - Workers: $WORKERS"
echo "   - Log Level: $LOG_LEVEL"
echo "============================================================================"
echo ""

# Запуск uvicorn
exec uvicorn api.main:app \
    --host 0.0.0.0 \
    --port "$PORT" \
    --workers "$WORKERS" \
    --log-level "$LOG_LEVEL" \
    --access-log \
    --no-server-header \
    --proxy-headers \
    --forwarded-allow-ips='*'

# ============================================================================
# NOTES
# ============================================================================
#
# В Azure App Service этот скрипт можно использовать через:
#   1. Dockerfile: CMD ["/app/azure/startup.sh"]
#   2. Azure Configuration: Startup Command = /app/azure/startup.sh
#
# Переменные окружения Azure:
#   - WEBSITES_PORT: порт, на котором Azure ожидает приложение
#   - WEBSITE_INSTANCE_ID: ID инстанса для масштабирования
#   - WEBSITE_HOSTNAME: hostname приложения
#
# ============================================================================
