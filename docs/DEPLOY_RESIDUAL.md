# Выкатка ветки `feat/residual-target` (и откат)

## Что меняется

Краткосрочная модель (30 мин / 1 ч / 2 ч) проигрывала прогнозу «как сейчас» по MAE, хотя по R²
выигрывала (сервер, 19.11: h=1 MAE 0.352 против 0.303, R² 0.57 против 0.34). Поэтому на карте почти
всё время был наивный прогноз.

Причина: регрессор учился на **квадратичной ошибке**, а оценивается по **MAE**. На реальных дорогах
балл часто не меняется между срезами. Модель с квадратичной ошибкой предсказывает *среднее* изменение
и размазывает небольшие сдвиги по всем участкам: R² растёт, MAE ухудшается.

Что сделано (`scripts/v2/train_v2.py`, `features_v2.py`, `predict_v2.py`):
1. **Цель = изменение относительно наивного прогноза**: `score = naive + model` (`meta.json → "target": "residual_naive"`).
2. **Функция потерь = абсолютная ошибка** (`reg:absoluteerror`): модель предсказывает *медианное* изменение.
   Там, где ничего не происходит, оно равно 0, то есть модель оставляет «как сейчас» и поправляет только там, где может.
3. `--compare`: на тех же строках дополнительно обучает прежнюю схему и пишет её метрики в
   `report.json → horizons.<h>.regression.variants` (для отчёта/защиты). Сохраняется только новая модель.
4. Старые модели без `"target"` в `meta.json` по-прежнему читаются как абсолютные (новый код + старые модели = ок).

Проверка (`scripts/v2/test_v2.py`, 7 тестов, все ok). Синтетический «липкий» город, где балл меняется в ~30% срезов:

| h | новая схема | прежняя схема | «как сейчас» |
|---|---|---|---|
| 30 мин | **MAE 0.220** | 0.312 | 0.247 |
| 2 ч | **MAE 0.544** | 0.581 | 0.624 |

Прежняя схема воспроизводит проблему сервера (MAE хуже наивного, R² лучше); новая обгоняет оба.
**На реальных данных это ещё не проверено** — для этого шаг 4 ниже (`--compare`).

Защита на карте не меняется: модель попадает на карту только на тех горизонтах, где по `report.json`
обогнала наивный прогноз (`predict_v2.choose`). БД, схема и API не меняются.

## Важно про откат

Новые модели предсказывают *изменение*. Если вернуть только старый код, он прочитает изменение как балл
и карта сломается. Поэтому **откат = код + папка `models_v2` из бэкапа** (команды ниже делают и то, и другое).

Ниже `SRV` — это сервер. Команды выполнять на Mac из корня репозитория, ветка `feat/residual-target`.

```bash
SRV="-p 34899 a.salimzhanov@188.127.36.40"
```

## 1. Бэкап на сервере

```bash
ssh $SRV 'cd ~/almaty-traffic && tar czf ~/backup-before-residual-$(date -u +%Y-%m-%d-%H%M).tgz scripts/v2 models_v2 && ls -lh ~/backup-before-residual-*'
```

## 2. Залить 5 изменённых файлов

```bash
rsync -av -e "ssh -p 34899" scripts/v2/features_v2.py scripts/v2/train_v2.py scripts/v2/predict_v2.py scripts/v2/recommend_v2.py scripts/v2/test_v2.py a.salimzhanov@188.127.36.40:almaty-traffic/scripts/v2/
```

## 3. Пересобрать образ и прогнать тесты в контейнере

```bash
ssh $SRV 'cd ~/almaty-traffic && docker compose --profile server up -d --build && docker compose --profile server exec -T collector python test_v2.py 2>&1 | grep "^ok\|Error\|assert"'
```
Должно быть 7 строк `ok:`. Если нет — сразу шаг «Откат».

## 4. Переобучить сейчас (с тем же lock, что и плановое обучение) и сравнить

```bash
ssh $SRV 'cd ~/almaty-traffic && docker compose --profile server exec -T collector bash -c "mkdir /app/models_v2/.train.lock && { python train_v2.py --days 28 --compare; python recommend_v2.py; rmdir /app/models_v2/.train.lock; }"'
```
Если пишет `mkdir: cannot create directory ... File exists` — идёт плановое обучение, повторить через пару минут.
В выводе по каждому горизонту: `MAE xgb … vs naive …` и `variants` (прежняя схема). Следующий срез (≤ 30 мин)
сам запишет прогноз; что попало на карту — в `models_v2/serving.json`:

```bash
ssh $SRV 'cat ~/almaty-traffic/models_v2/serving.json'
```

Дальше плановое обучение (03:00 Алматы) идёт уже по новой схеме — `run_scrape.sh` менять не нужно.

## Откат

Последний бэкап (2026-12-02 07:19 UTC, перед перекрытиями и «поднятием» пробок) — `~/backup-before-closures-lift-2026-12-02-0719.tgz`;
предыдущий (перед этой веткой) — `~/backup-before-residual-2026-12-01-1948.tgz`. Команда ниже берёт **самый свежий** `backup-before-residual-*`;
чтобы откатить только последнее изменение, замените шаблон на `~/backup-before-closures-lift-*.tgz`.

```bash
ssh $SRV 'cd ~/almaty-traffic && B=$(ls -t ~/backup-before-residual-*.tgz | head -1) && echo "restore $B" && docker compose --profile server stop collector && tar xzf "$B"; rmdir models_v2/.train.lock 2>/dev/null; docker compose --profile server up -d --build'
```
Возвращает прежние `scripts/v2` и `models_v2` и пересобирает образ. Сбор данных при этом стоит только пока
пересобирается образ (если попадёт на :02/:32 — один срез пропустится). Прогнозы новой модели, уже записанные в
таблицу `forecast`, остаются как история — на работу это не влияет.
