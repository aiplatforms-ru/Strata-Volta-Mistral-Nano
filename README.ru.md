# Strata Volta | Mistral 5 Nano

[English](README.md) · [Замеры](#bench) · [MIT](LICENSE)

Запуск Mistral 5 Nano (NemoChonk Nano 95B-A7B Preview) на одной Tesla V100 с 16 ГиБ. У каждого движка свои ядра экспертов и свой алгоритм ускорения генерации. В обоих профилях лимит 250 000 токенов, KV Q8_0 и опциональная обработка изображений на V100 и Xeon.

| Веса | Программа | Профиль |
|---|---|---|
| GSQ-RCO IQ3_S | `strata-nemochonk-gsq` | NCX, DMTP5, AVX2, сохранение состояния на границах сообщений, инструментов и изображений. Общая сборка для Original и Abliterated. |
| Gyro-M Fast | `strata-nemochonk-gyro` | Volta v9, эксперты с вращением, MTP глубины 2, блоки по 2048 токенов. Проверено на весах Abliterated. |

Независимая сборка AI Platforms из исходников. Скрипты загружают конкретные версии Strata, применяют патчи из репозитория и собирают программы на вашем компьютере. Совместимые файлы моделей нужно получить отдельно с соблюдением их лицензий.

## Сборка в Linux

Тестовая система - Ubuntu 24.04 x86_64, GCC 13, CMake 3.28, Python 3.12, CUDA Toolkit 12.9 (sm_70), Tesla V100-SXM2 16 GiB, Xeon E5-2673 v3 (AVX2, 12C/24T), 64 GiB RAM. Лимит memlock у тестового процесса составлял 48 ГиБ (50331648 КиБ). При ошибках закрепления памяти проверьте `ulimit -l`.

Сначала установите драйвер NVIDIA и CUDA Toolkit. Выберите новый каталог без пробелов в пути.

```bash
sudo apt install git build-essential cmake ninja-build binutils python3-venv
git clone https://github.com/aiplatforms-ru/Strata-Volta-Mistral-Nano.git
cd Strata-Volta-Mistral-Nano
export CUDA_HOME=/usr/local/cuda-12.9
python3 scripts/prepare.py
JOBS=4 bash scripts/build.sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r work/src/nano-gsq/terminal/requirements.txt
bash scripts/verify.sh
```

Для одного варианта передайте `nano-gsq` или `nano-gyro` в prepare.py и build.sh. Для verify.sh укажите имя соответствующей программы. При изменении патчей задайте новый абсолютный путь `WORK` для всех команд и обновите путь к requirements.txt. Для локальных клонов, названных по ключам из revisions.json, используйте `python scripts/prepare.py --offline /path/to/clones`.

## Файлы модели и локальный API

Сохраните имя NemoChonk...GSQ-RCO...gguf для выбора NCX. Для переключения между Original и Abliterated достаточно заменить путь к весам. У Gyro отдельная модель MTP в GGUF. Нужен каталог токенизатора Strata и соответствующий файл Vision в формате .strata. Интерфейс NCX обозначает гибридный путь как cpu, поскольку вход в обработчик идёт через CPU. Участие GPU проверьте по записи V100+Xeon encode в журнале.

Замените примеры путей своими. Запустите одну команду с `--check` для проверки путей и выбора API, затем уберите флаг для старта. Для текста без изображений уберите `--vision` и путь к нему.

```bash
A="$PWD/models"
python scripts/serve.py gsq --check \
  --model "$A/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf" \
  --draft "$A/NemoChonk-Nano-95B-A7B-DMTP5.strata" \
  --tokenizer "$A/tokenizer" --vision "$A/NemoChonk-Nano-95B-A7B-Vision.strata"

python scripts/serve.py gyro --check \
  --model "$A/NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf" \
  --draft "$A/mtp-Nano-95B-A7B-Q6_K.gguf" \
  --tokenizer "$A/tokenizer" --vision "$A/NemoChonk-Nano-95B-A7B-Vision.strata"
```

Температура 1, top_p 1, min_p 0,005. У Gyro можно передать `--expert-profile ФАЙЛ`. При старте создаётся рабочая копия профиля. Для сборки Gyro нужны и объектные файлы NCX с общим модулем Vision. Скрипт собирает их автоматически.

API работает без авторизации на локальном интерфейсе. Не открывайте порт в сеть. Перед сменой профиля остановите сервер через Ctrl+C. Журналы и настройки хранятся в `work/run/`.

```bash
curl -fsS http://127.0.0.1:8010/v1/models
curl -fsS http://127.0.0.1:8010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-volta","messages":[{"role":"user","content":"Write a Python gcd function."}],"max_tokens":512}'
```

## Тесты API без загрузки модели

Из корня репозитория в активном окружении Python. Проверены 52 теста обработки изображений и протокола NCX. Для сравнения сетки изображений с эталонной реализацией нужна дополнительная библиотека mistral-common.

```bash
python -m pip install 'mistral-common[image]==1.9.1'
(cd work/src/nano-gsq/terminal && python -B -m unittest serve.test_nemochonk_{kind,images,images_followup,ncx_protocol})
```

<a id="bench"></a>
## Результаты на тестовой системе

29 декабря 2026 года. Температура 1, top_p 1, min_p 0,005, рассуждения выключены. Скорости в ток/с. Три запроса Python и три SQL с лимитом 448 токенов. Скорость на коде рассчитана по общему числу токенов и суммарному времени генерации. В длинном тесте движок прочитал документ с нуля, нашёл три маркера, обработал скриншот и продолжил писать код с тем же префиксом. Время Vision указано в секундах только для кодировщика.

| Профиль | Вход | Префилл | Код | Код при 249k | Vision 840x476 | Vision 1204x1204 |
|---|---:|---:|---:|---:|---:|---:|
| GSQ-RCO Original | 249210 | 1013.75 | 90.90 | 80.76 | 1.387 | 5.810 |
| GSQ-RCO Abliterated | 249210 | 1013.13 | 91.22 | 80.12 | 1.502 | 5.851 |
| Gyro-M Fast Abliterated | 249164 | 928.78 | 87.99 | 73.16 | 1.251 | 5.763 |

Это замеры периода оптимизации. Скорость зависит от запроса, пропускной способности памяти и PCIe, состояния кеша и доли принятых предложений MTP. Проверка сборки подтверждает доступность библиотек, наличие ядер SM70 и импорт API. Она не измеряет скорость и не проверяет совместимость весов.

## Исходники и авторство

- `nano-gsq` - [Niko1221/Strata @ 464a7bde8c](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c)
- `nano-gyro` - [grogroningem-code/Strata @ da38ca388c](https://github.com/grogroningem-code/Strata/tree/da38ca388c54519733395940ab27ce3f36c58a20)

Условия лицензий и авторство исходных проектов сохранены. См. [LICENSE](LICENSE), [NCX](licenses/NemoChonk.md), [Gyro](licenses/NemoChonk-Gyro.md) и уведомления в загруженных исходниках.
