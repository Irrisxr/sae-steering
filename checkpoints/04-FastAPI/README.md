# SAE Steering API

Исследовательский сервис для сравнения способов управления тоном ответов Gemma 3 1B-IT. Основной сценарий — прочитать результаты эксперимента или пересчитать метрики на выбранной категории запросов. Каталог содержит два исходных эксперимента, `ratings-06` и `pairs-01`. Новые расчёты и их метрики сохраняются в PostgreSQL.

## Запуск в Docker

Из корня полного репозитория выполните:

```bash
cd checkpoints/04-FastAPI
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python setup_auth.py
docker compose up --build -d --wait
```

`setup_auth.py` запросит логин и пароль и создаст локальный `.env` с хешем Argon2, секретом JWT и паролем PostgreSQL. Если `.env` уже есть, добавьте `POSTGRES_PASSWORD` по образцу из `.env.example`. Храните реальные значения в `.env`. Порт API меняется через `API_PORT`, по умолчанию он равен 8000.

Документация с запросами и схемами Pydantic доступна в [Swagger](http://127.0.0.1:8000/docs).

```bash
curl --fail 'http://127.0.0.1:8000/experiments?protocol=ratings&limit=1'
```

Ожидается HTTP 200 и JSON с `"total": 1` и единственным элементом `items`, у которого `"id": "ratings-06"`, `"protocol": "ratings"`, `"status": "completed"` и `"n_prompts": 100`. Этот пример рассчитан на свежую базу. `GET /health` возвращает `"status": "ok"`, когда каталог и БД доступны.

## Миграции и данные

Compose ждёт готовности PostgreSQL. При старте контейнер API выполняет `alembic upgrade head`, затем запускает Uvicorn. Применить миграции отдельно можно так:

```bash
docker compose up -d --wait db
docker compose run --rm --build api alembic upgrade head
```

Исходные данные входят в репозиторий. При сборке Docker копирует нужные CSV и JSON из `checkpoints/03-steering`. Сервис проверяет версии файлов и при первом обращении загружает из них исходные эксперименты. На пустой базе список уже содержит `ratings-06` и `pairs-01` после этой загрузки. Отдельная команда импорта для них не нужна.

Пользовательские расчёты живут в томе `postgres-data` и переживают `docker compose down` и повторный запуск. Команда `docker compose down -v` удаляет томы проекта. Для восстановления статусов после остановки запускайте один экземпляр API с одним процессом Uvicorn. При запуске оставшиеся в статусе `running` расчёты получают статус `failed`.

## Проверка защищённого сценария

1. В Swagger вызовите `POST /auth/token` с логином и паролем, которые указали в `setup_auth.py`. Вставьте полученный `access_token` в **Authorize**.
2. Выполните `POST /experiments` с телом `{"source_experiment_id":"ratings-06","category":"travel","n_boot":100}`. Ожидается `201` с ID нового расчёта.
3. Откройте `GET /experiments/{id}/metrics` и `GET /experiments/{id}/examples`. После пересоздания контейнеров те же запросы возвращают сохранённый результат.
4. Выполните `DELETE /experiments/{id}` с токеном владельца. Ожидается `204`. При последующем чтении ID возвращает `404`. Без действительного токена удаление возвращает `401`, а ID остаётся доступен.

На примере `POST /experiments` видно, как связаны модули. `schemas.py` проверяет тело запроса, `auth.py` проверяет JWT и передаёт логин через `Depends`. `routes.py` получает хранилище, которое работает с выданной через `Depends` сессией SQLAlchemy. Затем `catalog.py` пересчитывает метрики, а `storage.py` записывает результат в PostgreSQL. Схема `ExperimentRead` описывает ответ в Swagger.

`GET /experiments` поддерживает фильтры `protocol`, `status`, `dataset_version` и параметры `limit`, `offset`. Фильтрация применяется до сортировки по ID и разбивки на страницы.

## Локальный запуск и тесты

Из `checkpoints/04-FastAPI`:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m alembic upgrade head
.venv/bin/python -m uvicorn main:app --workers 1
```

При локальном запуске для авторизации добавьте `--env-file .env` к команде Uvicorn. Без настроек подключения локальная схема создаётся в `data/local.sqlite3`. Чтобы использовать другую базу, задайте `DATABASE_URL` в окружении обеих команд, Alembic и Uvicorn.

Тесты вызывают все 10 операций API через `TestClient`. Они используют синтетические данные и отдельную временную БД, схему которой создаёт Alembic. Проверяются ответы `422`, `401`, `403` и `404`, последовательные страницы и сохранение изменений после повторного запуска API.

## Генерация на GPU

Основной исследовательский сценарий работает на CPU. Для `POST /forward` с реальной моделью используйте Linux с NVIDIA GPU, драйвером для CUDA 13.0 и NVIDIA Container Toolkit. Предоставьте учётной записи Hugging Face доступ к весам Gemma и укажите `HF_TOKEN` в `.env`.

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d --wait
```

Модель загружает веса по первому запросу и кэширует их в томе `api-data`. Для `method=steering` доступны `Sadness` и `Frustration`. В конфигурации CPU запрос генерации с действительным токеном возвращает `503`. Успешные сценарии генерации в тестах используют тестовую модель.

[Настройка GPU в Docker Compose](https://docs.docker.com/compose/how-tos/gpu-support/) · [PyTorch для CUDA 13.0](https://download.pytorch.org/whl/cu130/torch/)
