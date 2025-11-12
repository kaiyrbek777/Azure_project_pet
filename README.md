# ML Model Deployment to Azure

Production-ready проект для деплоя модели машинного обучения с полным CI/CD пайплайном и развертыванием в Azure.

[![CI/CD Pipeline](https://github.com/yourusername/ml-deploy-azure/workflows/CI/CD%20Pipeline/badge.svg)](https://github.com/yourusername/ml-deploy-azure/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109.0-009688.svg)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-ready-brightgreen.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Описание проекта

Этот репозиторий демонстрирует полный цикл разработки и развертывания ML модели от обучения до production deployment в Azure. Проект включает:

- Обучение модели классификации (RandomForest на датасете Iris)
- REST API для инференса (FastAPI)
- Полное тестовое покрытие (pytest)
- Контейнеризация (Docker)
- CI/CD пайплайн (GitHub Actions)
- Развертывание в Azure (App Service / Container Instances)

## Архитектура проекта

```
ml-deploy-azure/
│
├── src/                          # Основной код ML модели
│   ├── train_model.py           # Скрипт обучения модели
│   ├── inference.py             # Логика предсказаний
│   └── model.pkl                # Обученная модель
│
├── api/                         # FastAPI приложение
│   ├── main.py                  # Основной файл API
│   └── schemas.py               # Pydantic модели
│
├── tests/                       # Тесты
│   ├── test_model.py           # Юнит-тесты для модели
│   └── test_api.py             # Интеграционные тесты API
│
├── azure/                       # Azure конфигурация
│   ├── azure_deploy_config.json # Параметры развёртывания
│   └── startup.sh              # Стартовый скрипт
│
├── .github/
│   └── workflows/
│       └── ci_cd.yml           # GitHub Actions workflow
│
├── requirements.txt             # Python зависимости
├── Dockerfile                   # Образ контейнера
├── docker-compose.yml          # Локальная разработка
├── .env.example                # Шаблон переменных окружения
└── README.md                   # Документация
```

## Технологический стек

### Backend & ML
- **Python 3.11** - основной язык
- **FastAPI** - веб-фреймворк для API
- **Scikit-learn** - ML библиотека
- **Pydantic** - валидация данных
- **Uvicorn** - ASGI сервер

### DevOps & Infrastructure
- **Docker** - контейнеризация
- **Docker Compose** - локальная оркестрация
- **GitHub Actions** - CI/CD
- **Azure Container Registry** - хранение образов
- **Azure App Service** - хостинг приложения

### Testing & Quality
- **pytest** - тестирование
- **pytest-cov** - покрытие кода
- **flake8** - линтинг

## Быстрый старт

### Предварительные требования

- Python 3.11+
- Docker & Docker Compose
- Git
- Azure CLI (для деплоя в Azure)

### Локальная разработка

#### 1. Клонирование репозитория

```bash
git clone https://github.com/yourusername/ml-deploy-azure.git
cd ml-deploy-azure
```

#### 2. Создание виртуального окружения

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# или
venv\Scripts\activate  # Windows
```

#### 3. Установка зависимостей

```bash
pip install -r requirements.txt
```

#### 4. Обучение модели

```bash
python src/train_model.py
```

Вывод:
```
============================================================
🚀 ЗАПУСК ОБУЧЕНИЯ ML МОДЕЛИ
============================================================
📊 Загрузка датасета Iris...
✅ Данные загружены: 120 train samples, 30 test samples

🔨 Обучение модели RandomForestClassifier...
✅ Модель обучена!

📈 Оценка качества модели...
🎯 Accuracy: 1.0000

💾 Сохранение модели в /path/to/src/model.pkl...
✅ Модель сохранена! Размер файла: 85.23 KB

✨ ОБУЧЕНИЕ ЗАВЕРШЕНО УСПЕШНО!
============================================================
```

#### 5. Запуск API локально

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

API будет доступен по адресу: http://localhost:8000

Документация API: http://localhost:8000/docs

#### 6. Тестирование API

```bash
# Health check
curl http://localhost:8000/health

# Предсказание
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }'
```

Ожидаемый ответ:
```json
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
```

### Запуск с Docker

#### Сборка и запуск

```bash
# Обучение модели перед сборкой образа
python src/train_model.py

# Сборка Docker образа
docker build -t ml-api:latest .

# Запуск контейнера
docker run -p 8000:8000 ml-api:latest
```

#### Использование Docker Compose

```bash
# Production режим
docker-compose up ml-api

# Development режим (с hot-reload)
docker-compose --profile dev up ml-api-dev

# Запуск тестов
docker-compose --profile test up ml-api-test

# Фоновый режим
docker-compose up -d ml-api
```

## API Endpoints

### GET /
Корневой endpoint с информацией об API

**Ответ:**
```json
{
  "message": "🌸 ML Model Inference API",
  "version": "1.0.0",
  "status": "running",
  "documentation": {
    "swagger": "/docs",
    "redoc": "/redoc"
  }
}
```

### GET /health
Health check endpoint

**Ответ:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2024-01-15T10:30:45.123456",
  "version": "1.0.0"
}
```

### GET /model/info
Информация о модели

**Ответ:**
```json
{
  "model_type": "RandomForestClassifier",
  "trained_at": "2024-01-15T10:00:00",
  "sklearn_version": "1.3.0",
  "feature_names": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
  "target_names": ["Setosa", "Versicolor", "Virginica"],
  "n_features": 4,
  "n_classes": 3
}
```

### POST /predict
Предсказание для одного образца

**Запрос:**
```json
{
  "sepal_length": 6.2,
  "sepal_width": 2.9,
  "petal_length": 4.3,
  "petal_width": 1.3
}
```

**Ответ:**
```json
{
  "prediction": "Versicolor",
  "prediction_id": 1,
  "confidence": 0.89,
  "probabilities": {
    "Setosa": 0.02,
    "Versicolor": 0.89,
    "Virginica": 0.09
  },
  "input_features": {...},
  "timestamp": "2024-01-15T10:30:45.123456"
}
```

### POST /predict/batch
Батч-предсказания (до 100 образцов)

**Запрос:**
```json
{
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
    }
  ]
}
```

**Ответ:**
```json
{
  "predictions": [...],
  "count": 2,
  "timestamp": "2024-01-15T10:30:45.123456"
}
```

## Тестирование

### Запуск всех тестов

```bash
pytest tests/ -v
```

### Запуск с покрытием

```bash
pytest tests/ -v --cov=src --cov=api --cov-report=html
```

Отчет о покрытии будет доступен в `htmlcov/index.html`

### Тестирование отдельных модулей

```bash
# Тесты модели
pytest tests/test_model.py -v

# Тесты API
pytest tests/test_api.py -v
```

## Деплой в Azure

### Вариант 1: Azure App Service (рекомендуется)

#### Шаг 1: Создание ресурсов Azure

```bash
# Авторизация в Azure
az login

# Создание Resource Group
az group create --name ml-api-rg --location eastus

# Создание Container Registry
az acr create \
  --resource-group ml-api-rg \
  --name mlapiregistry \
  --sku Basic \
  --admin-enabled true

# Создание App Service Plan
az appservice plan create \
  --name ml-api-plan \
  --resource-group ml-api-rg \
  --sku B1 \
  --is-linux

# Создание Web App
az webapp create \
  --resource-group ml-api-rg \
  --plan ml-api-plan \
  --name ml-fastapi-demo \
  --deployment-container-image-name nginx
```

#### Шаг 2: Сборка и пуш образа

```bash
# Обучение модели
python src/train_model.py

# Получение credentials ACR
az acr credential show --name mlapiregistry

# Login в ACR
docker login mlapiregistry.azurecr.io

# Сборка образа
docker build -t mlapiregistry.azurecr.io/ml-api:latest .

# Push в ACR
docker push mlapiregistry.azurecr.io/ml-api:latest
```

#### Шаг 3: Настройка Web App

```bash
# Настройка контейнера
az webapp config container set \
  --name ml-fastapi-demo \
  --resource-group ml-api-rg \
  --docker-custom-image-name mlapiregistry.azurecr.io/ml-api:latest \
  --docker-registry-server-url https://mlapiregistry.azurecr.io \
  --docker-registry-server-user <username> \
  --docker-registry-server-password <password>

# Настройка порта
az webapp config appsettings set \
  --resource-group ml-api-rg \
  --name ml-fastapi-demo \
  --settings WEBSITES_PORT=8000

# Перезапуск
az webapp restart --name ml-fastapi-demo --resource-group ml-api-rg
```

#### Шаг 4: Проверка деплоя

```bash
# Health check
curl https://ml-fastapi-demo.azurewebsites.net/health

# Тестовый запрос
curl -X POST https://ml-fastapi-demo.azurewebsites.net/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

### Вариант 2: Azure Container Instances

```bash
# Создание Container Instance
az container create \
  --resource-group ml-api-rg \
  --name ml-api-container \
  --image mlapiregistry.azurecr.io/ml-api:latest \
  --cpu 1 \
  --memory 1.5 \
  --registry-login-server mlapiregistry.azurecr.io \
  --registry-username <username> \
  --registry-password <password> \
  --dns-name-label ml-api-unique \
  --ports 8000

# Получение URL
az container show \
  --resource-group ml-api-rg \
  --name ml-api-container \
  --query ipAddress.fqdn \
  --output tsv
```

### Вариант 3: One-command деплой

```bash
# Простой деплой через az webapp up
az webapp up \
  --name ml-fastapi-demo \
  --resource-group ml-api-rg \
  --sku B1 \
  --location eastus
```

## CI/CD с GitHub Actions

### Настройка GitHub Secrets

Добавьте следующие secrets в GitHub репозиторий:

1. `AZURE_CREDENTIALS` - Service Principal JSON
2. `AZURE_REGISTRY_LOGIN_SERVER` - например, `mlapiregistry.azurecr.io`
3. `AZURE_REGISTRY_USERNAME` - username ACR
4. `AZURE_REGISTRY_PASSWORD` - password ACR

### Получение Azure Credentials

```bash
az ad sp create-for-rbac \
  --name "ml-api-github-actions" \
  --role contributor \
  --scopes /subscriptions/{subscription-id}/resourceGroups/ml-api-rg \
  --sdk-auth
```

Скопируйте весь JSON вывод в GitHub Secret `AZURE_CREDENTIALS`.

### Автоматический деплой

После настройки секретов, каждый push в `main` ветку автоматически:
1. Запустит тесты
2. Соберет Docker образ
3. Загрузит образ в Azure Container Registry
4. Задеплоит в Azure App Service

## Мониторинг и логирование

### Просмотр логов Azure

```bash
# Stream логов
az webapp log tail --name ml-fastapi-demo --resource-group ml-api-rg

# Скачать логи
az webapp log download --name ml-fastapi-demo --resource-group ml-api-rg
```

### Application Insights (опционально)

```bash
# Создание Application Insights
az monitor app-insights component create \
  --app ml-api-insights \
  --location eastus \
  --resource-group ml-api-rg

# Получение Instrumentation Key
az monitor app-insights component show \
  --app ml-api-insights \
  --resource-group ml-api-rg \
  --query instrumentationKey
```

## Производительность

### Бенчмарки

- Latency (p50): ~50ms
- Latency (p99): ~150ms
- Throughput: ~500 req/sec (4 workers)
- Model inference time: ~5ms

### Оптимизация

1. **Масштабирование workers**: Изменить `--workers` в Dockerfile
2. **Кеширование модели**: Модель загружается один раз при старте
3. **Батч-предсказания**: Используйте `/predict/batch` для множественных предсказаний
4. **Azure Autoscaling**: Настройте автомасштабирование в App Service Plan

## Устранение неполадок

### Модель не загружается

```bash
# Проверьте наличие model.pkl
ls -la src/model.pkl

# Переобучите модель
python src/train_model.py
```

### Docker контейнер не запускается

```bash
# Проверьте логи
docker logs <container_id>

# Проверьте health check
docker inspect --format='{{.State.Health}}' <container_id>
```

### API возвращает 503

```bash
# Проверьте health endpoint
curl http://localhost:8000/health

# Проверьте, что модель обучена
python src/inference.py
```

## Roadmap

- [ ] Добавить аутентификацию (JWT)
- [ ] Интеграция с Azure Key Vault
- [ ] A/B тестирование моделей
- [ ] Логирование предсказаний в БД
- [ ] Prometheus метрики
- [ ] Grafana дашборды
- [ ] Kubernetes deployment
- [ ] Model versioning

## Участие в разработке

1. Fork репозиторий
2. Создайте feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit изменения (`git commit -m 'Add some AmazingFeature'`)
4. Push в branch (`git push origin feature/AmazingFeature`)
5. Откройте Pull Request

## Лицензия

Этот проект распространяется под лицензией MIT. См. файл `LICENSE` для деталей.

## Контакты

ML Engineering Team - ml-team@example.com

Project Link: [https://github.com/yourusername/ml-deploy-azure](https://github.com/yourusername/ml-deploy-azure)

## Благодарности

- [FastAPI](https://fastapi.tiangolo.com/)
- [Scikit-learn](https://scikit-learn.org/)
- [Azure Documentation](https://docs.microsoft.com/azure/)
- [Docker](https://www.docker.com/)

---

Сделано с ❤️ ML Engineering Team
