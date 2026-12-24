# Как запустить эксперимент локально

[Цель и методика](EXPERIMENT.md) | [Отчет](REPORT.md) | [Сохраненные результаты](results)

В папке [tone_prompting](tone_prompting) лежат шесть ноутбуков для восьми тонов. Для первого прогона запусти их по порядку. Если нужные результаты уже есть, можно начать с того этапа, для которого собраны входные файлы.

## Запуск

1. Открой ноутбук в Jupyter или VS Code. Рабочей папкой ядра может быть корень репозитория, `checkpoints`, `03-steering` или папка самого ноутбука. Пути ниже указаны относительно `checkpoints/03-steering`.
2. Установи зависимости нужного окружения из таблицы ниже. Для 03 достаточно CPU. Остальные ноутбуки используют GPU с CUDA. Для скачивания весов нужен интернет.
3. Для 01, 04–06 и `update/steering.ipynb` задай переменную окружения `HF_TOKEN` или добавь строку `HF_TOKEN=...` в файл `.env` рядом с ноутбуком. Токен должен давать доступ к весам Gemma и нужным SAE.
4. Выполни ячейки сверху вниз. Ноутбуки читают исходные файлы из [tone_prompting](tone_prompting) и [data](data). Новые результаты 01–06 сохраняются в `runs/<имя_ноутбука>/<id_запуска>/`, а результаты отдельного эксперимента — в `update/runs/<RUN>/`.

Для каждого входного файла предыдущего этапа ноутбук сначала ищет локальный результат в `runs`. Если его нет, используется сохранённый результат из [results](results). Если нашлось несколько запусков, укажи нужный файл в настройках через `INPUT_FILE`, `GENERATIONS_FILE`, `SCORES_FILE`, `SHORTLIST_FILES` или `SELECTION_FILE`. Например, для пересчёта 03 по исходным оценкам задай `INPUT_FILE = RESULTS / "02_rate_dev_answers/tone_dev_scores.json"`.

## Повторный запуск

Начинай с чистого ядра и выполняй ячейки сверху вниз. В разделе «Воспроизводимость эксперимента» задан `SEED = 42`. Ноутбуки с GPU задают `CUBLAS_WORKSPACE_CONFIG` до инициализации CUDA и включают строгий детерминированный режим PyTorch. Если для операции нет детерминированной реализации, выполнение остановится. Для повторного расчёта на том же оборудовании сохрани версии библиотек, точность вычислений, порядок запросов и размеры батчей.

Для новых запусков подготовлены два независимых окружения под CPython 3.12 и Linux x86-64. Сборки PyTorch взяты из сохранённых запусков. Остальные версии закреплены для дальнейших экспериментов, поскольку полных списков пакетов старых запусков нет.

| Ноутбуки | Зависимости | Сборка PyTorch |
|---|---|---|
| 01–06 | [tone_prompting/requirements.txt](tone_prompting/requirements.txt) | `2.11.0+cu130` |
| [steering.ipynb](update/steering.ipynb) | [update/requirements.txt](update/requirements.txt) | `2.13.0+cu126` |

В отдельном виртуальном окружении из каталога нужного ноутбука выполни `python -m pip install -r requirements.txt`. Ноутбуки 01 и 02 записывают фактические версии библиотек в `payload.config.environment`, 03 сохраняет `reproducibility.json`, 04–06 включают их в манифест запуска.

В `update/steering.ipynb` параметры хранятся в `update/runs/<RUN>/config.json`. Для продолжения оставь прежнее значение `RUN`. Если поменялись параметры, окружение или формат старого кэша, укажи новое имя `RUN`. Для независимой проверки с нуля используй пустой каталог запуска без подключённого кэша.

## Что передать между этапами

| Ноутбук | Вход | Что делает и что сохраняет |
|---|---|---|
| [01. Генерация](tone_prompting/01_generate_dev_answers.ipynb) | [tone_dev_prompts.json](tone_prompting/tone_dev_prompts.json) | Gemma дает 20 обычных ответов и 160 ответов с инструкцией. Тексты и токены попадают в `tone_dev_generations.json`. |
| [02. Оценка](tone_prompting/02_rate_dev_answers.ipynb) | `tone_dev_generations.json` из 01 и [исходные запросы](tone_prompting/tone_dev_prompts.json) для сверки | Qwen оценивает тон, выполнение задачи и связность. Итоговый файл `tone_dev_scores.json` содержит 320 строк оценок и настройки моделей. |
| [03. Сравнение инструкций](tone_prompting/03_compare_dev_tones.ipynb) | `tone_dev_scores.json` из 02 | Считает разности для каждого запроса, средние по тонам и интервалы. Сохраняет `paired_dev.csv`, `tone_summary.csv`, `macro_summary.csv` и `tone_effects.png`. |
| [04. Подбор фичей и силы](tone_prompting/04_steer_dev_tones.ipynb) | `tone_dev_generations.json` из 01 и `tone_dev_scores.json` из 02 | Проверяет 48 вариантов на 20 запросах. Список для 05 лежит в `all_tones/steering_pilot_shortlist.json`. |
| [05. Проверка финалистов](tone_prompting/05_confirm_dev_tones.ipynb) | `steering_pilot_shortlist.json` из 04, `tone_dev_scores.json` из 02 и [splits.csv](data/splits.csv) | Проверяет финалистов на 80 новых запросах. Файл `steering_confirm_selection.json` содержит выбор для каждого тона и настройки для 06. |
| [06. Итоговый тест](tone_prompting/06_compare_test_tones.ipynb) | `steering_confirm_selection.json` из 05 и [splits.csv](data/splits.csv) | Сравнивает методы на 100 отложенных запросах. Сохраняет таблицы, примеры и графики. |

В 04 каталог из 16 фичей уже есть в коде. Отдельная [копия каталога](tone_prompting/04_tone_candidates.json) нужна для просмотра меток, слоев, ID и максимумов активации. Если среда судьи совпадает с 02, этап 04 берет готовые оценки обычных ответов и ответов с инструкциями. При смене среды судья оценивает эти тексты заново.

## Где посмотреть готовые результаты

В [results](results) есть папка для каждого из шести ноутбуков. Результаты 03 пересчитаны локально по сохраненным оценкам 02. Для повторного расчета достаточно файла `tone_dev_scores.json`.

| Папка | Основные файлы |
|---|---|
| [01_generate_dev_answers](results/01_generate_dev_answers) | [180 ответов Gemma с токенами](results/01_generate_dev_answers/tone_dev_generations.json) и [кэш отдельных ответов](results/01_generate_dev_answers/cache) |
| [02_rate_dev_answers](results/02_rate_dev_answers) | [320 оценочных записей Qwen и настройки судьи](results/02_rate_dev_answers/tone_dev_scores.json) |
| [03_compare_dev_tones](results/03_compare_dev_tones) | [160 пар ответов](results/03_compare_dev_tones/paired_dev.csv), [сводка по тонам](results/03_compare_dev_tones/tone_summary.csv), [средние по всем тонам](results/03_compare_dev_tones/macro_summary.csv) и [график](results/03_compare_dev_tones/tone_effects.png) |
| [04_steer_dev_tones](results/04_steer_dev_tones) | [Все ответы](results/04_steer_dev_tones/all_tones/steering_pilot_answers.csv), [сводка](results/04_steer_dev_tones/all_tones/steering_pilot_summary.csv) и [финалисты](results/04_steer_dev_tones/all_tones/steering_pilot_shortlist.json) |
| [05_confirm_dev_tones](results/05_confirm_dev_tones) | [Сводка](results/05_confirm_dev_tones/steering_confirm_summary.csv), [статус каждого тона](results/05_confirm_dev_tones/steering_confirm_status.csv) и [выбранные параметры](results/05_confirm_dev_tones/steering_confirm_selection.json) |
| [06_compare_test_tones](results/06_compare_test_tones) | [Ответы](results/06_compare_test_tones/test_answers.csv), [средние](results/06_compare_test_tones/test_summary.csv), [разности и интервалы](results/06_compare_test_tones/test_paired_differences.csv) и [примеры](results/06_compare_test_tones/test_examples.csv) |

В 01 и 02 настройки записаны в поле `payload.config` итогового JSON. В 04-06 их описывает файл с `manifest` в названии. В этих трех папках `answers` хранит ответы, а `ratings` или `scores` содержит оценки судьи.

## Как читать таблицы

- На этапах 04 и 05 столбцы `d_tone`, `d_task` и `d_coherence` показывают разность между стирингом и обычным ответом. В 04 столбцы `vs_prompt_*` сравнивают стиринг с инструкцией.
- Значение `eligible = True` означает, что тон усилился, а выполнение задачи и связность снизились максимум на 0,25 балла каждый. В 04 остаются до двух вариантов на тон, в 05 остается один. При равном приросте тона выигрывает меньший KL.
- В 06 столбец `delta` равен среднему баллу `method` минус средний балл `reference`. Границы 95%-го интервала записаны в `low95` и `high95`.
- Если в 05 фича не выбрана, в 06 для этого тона сравниваются только обычный ответ и ответ с инструкцией.

## Как продолжить прерванный запуск

Для 04 можно задать список тонов в `TARGETS`. Каждый частичный результат будет в папке `part_...`. Для 05 собери списки из одного запуска, чтобы вместе они охватывали все восемь тонов.

Для 05 и 06 настройка `START, STOP = 0, None` обрабатывает всю выборку. Для работы частями укажи, например, `0, 20`, затем `20, 40`. Правая граница исключается. Оставь папку предыдущего запуска в `runs`. При совпадении настроек, типа GPU и версий библиотек ноутбук подхватит готовые ответы и оценки. Итоговые файлы появятся, когда будут собраны все 80 или 100 запросов.

