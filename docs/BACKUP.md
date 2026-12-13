# Бэкап базы

## Что сохраняется
- **Скрипт:** `scripts/v2/backup_db.sh` — раз в день в 13:45 по Алматы (crontab пользователя на сервере, хост).
- **Каждая база города** (`traffic` — Алматы, `traffic_astana` — Астана) сохраняется целиком через `pg_dump -Fc`, кроме **строк** трёх таблиц прогнозов:
  - `forecast`, `forecast_reason`, `forecast_long` (во всех схемах, включая `own`);
  - их структура в дампе есть, сами строки модели посчитают заново;
  - это ~35 ГБ из 48.
- **Главное в дампе:** `traffic_obs` (все наблюдения — собрать заново невозможно), граф дорог, перекрытия, необычные пробки, погода, ручные проверки, история сверки и прогнозов на 3 недели.
- **Куда:** `<папка города>/data/v2/backups/<база>-ГГГГ-ММ-ДД.dump`, хранятся 7 последних. Лог: `~/almaty-traffic/data/v2/logs/backup.log`.
- **Проверка:** каждый дамп читается `pg_restore --list` и только потом встаёт на место.
  - Ошибка → Telegram.
  - Последний бэкап старше 26 ч → `health.py` (значок в шапке сайта и Telegram).
- **Ограничение:** копии лежат на том же сервере. От ошибки в базе или неудачной миграции спасают, от потери диска или сервера — нет. Следующий шаг — копия вне сервера.

## Сделать бэкап вручную
```bash
~/almaty-traffic/scripts/v2/backup_db.sh
```

## Восстановить
Сначала в **отдельную** базу, проверить, и только потом подменять:
```bash
F=~/almaty-traffic/data/v2/backups/traffic-2026-12-14.dump
docker exec traffic_db createdb -U traffic traffic_restore
docker exec -i traffic_db pg_restore -U traffic -d traffic_restore --no-owner < "$F"
docker exec traffic_db psql -U traffic -d traffic_restore -c "select count(*), max(ts) from traffic_obs"
```
- Быстрее, в 4 потока: сначала `docker cp "$F" traffic_db:/tmp/`, потом `pg_restore ... -j 4 /tmp/<файл>` (параллельно работает только с файлом, не со stdin).
- Чтобы заменить рабочую базу:
  1. остановить сборщик и API (`docker compose --profile server stop collector api`);
  2. переименовать базы: `ALTER DATABASE traffic RENAME TO traffic_broken; ALTER DATABASE traffic_restore RENAME TO traffic`;
  3. запустить сборщик и API.
  - Прогнозы появятся со следующего среза. Прогноз на 3 недели — со следующей ночи, или сразу через `forecast_long.py`.

## Только одну таблицу
```bash
docker exec -i traffic_db pg_restore -U traffic -d traffic_restore --no-owner -t manual_check < "$F"
```
