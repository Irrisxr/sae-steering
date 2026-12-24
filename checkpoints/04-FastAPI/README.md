# SAE Steering API

Сервис показывает результаты экспериментов с тоном ответов Gemma 3 1B-IT. Исходные эксперименты `ratings-06` и `pairs-01` читаются из файлов чекпоинта 03. Пользовательские пересчёты и их метрики сохраняются в SQLite. Готовые данные и пересчёт доступны на CPU.

## Запуск в Docker

Команды выполняются из `checkpoints/04-FastAPI` в полном репозитории.

```bash
docker compose up --build -d --wait
curl --fail http://127.0.0.1:8000/health
```

Swagger доступен по адресу [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Для другого порта задайте `API_PORT` в `.env` или передайте его при запуске. `/health` проверяет чтение каталога и доступность SQLite. Состояние генерации отображается в поле `inference`.

База лежит в томе Compose `api-data`. Обычный `docker compose down` сохраняет том для следующего запуска. Удаление тома через `down -v` удаляет все пользовательские расчёты и кэш весов. Прерванные при остановке запуски помечаются как `failed` при следующем старте. Используйте один экземпляр API и один процесс Uvicorn на файл базы.

## Авторизация

Публичные GET-операции работают сразу. Для создания и удаления пересчётов, а также для генерации нужны `JWT_SECRET` и `API_USERS`. Создайте `.env` с новым секретом и хешем пароля. Скрипт попросит ввести логин и пароль.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python setup_auth.py
docker compose up -d --wait
```

Если `.env` уже есть, настройте его по `.env.example`. `API_USERS` содержит JSON, в котором каждому логину соответствует хеш Argon2. Срок JWT задаётся в минутах через `JWT_TTL_MINUTES`.

В Swagger выполните `POST /auth/token` с полями `login` и `password`. Скопируйте `access_token` в диалог **Authorize**. Затем можно выполнить `POST /experiments` с таким телом:

```json
{
  "source_experiment_id": "ratings-06",
  "category": "travel",
  "seed": 42,
  "n_boot": 100
}
```

Ответ содержит ID расчёта. По нему можно прочитать метрики и примеры через `GET /experiments/{id}/metrics` и `GET /experiments/{id}/examples`. Владелец может удалить расчёт через `DELETE /experiments/{id}`.

## Генерация на GPU

Для `POST /forward` с реальной моделью используйте Linux с NVIDIA GPU, драйвером для CUDA 13.0 и NVIDIA Container Toolkit. Предоставьте учётной записи Hugging Face доступ к весам Gemma и укажите её `HF_TOKEN` в `.env`.

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d --wait
```

Модель загружается по первому запросу. Веса кэшируются в томе `api-data`. Для `method=steering` доступны `Sadness` и `Frustration`. В обычной конфигурации без GPU генерация возвращает `503`.

[Настройка GPU в Docker Compose](https://docs.docker.com/compose/how-tos/gpu-support/) · [PyTorch для CUDA 13.0](https://download.pytorch.org/whl/cu130/torch/)

## Локальный запуск и тесты

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m uvicorn main:app --workers 1
```

Для локального запуска с авторизацией добавьте `--env-file .env` к команде Uvicorn. Переменная `DATABASE_PATH` задаёт путь к SQLite. По умолчанию локальная база создаётся в `data/experiments.sqlite3`.

Тесты вызывают все 10 операций API и проверяют Swagger. Для проверок используются результаты чекпоинта 03 и временная SQLite. В успешных сценариях `/forward` тестовая модель проверяет, как маршрут передаёт запрос и формирует ответ. CUDA, веса и токен Hugging Face для запуска тестов не нужны.
