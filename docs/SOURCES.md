# Лист ресурсов: откуда берутся данные

Все данные — из открытых источников. Семь из них сервер читает сам по расписанию (отмечены ⏱), остальные обновляются
вручную, когда меняется закон или карта. Проверено 25.12.2026.

## Пробки в городах

| Источник | Что берём | Как часто | Скрипт | Где хранится |
|---|---|---|---|---|
| ⏱ [Яндекс Карты, слой «Пробки»](https://yandex.kz/maps/) | цвет пробок на улицах, тайлы z16: Алматы 2 226, Астана 2 401 | каждые 30 мин, ~2,5 мин на город | `scripts/v2/scraper_v2.py` | PostgreSQL `traffic_obs`, `scrape_run` |
| [OpenStreetMap](https://www.openstreetmap.org/) (Overpass) | улицы двух городов: 80 592 и 68 088 участков | один раз на город | `download_osm_roads.py`, `build_graph.py` | `data/osm/`, PostgreSQL `road_edge` |
| ⏱ [Open-Meteo](https://open-meteo.com/) | погода слота: температура, дождь, снег | каждые 30 мин | `scripts/v2/weather.py` | PostgreSQL `weather_obs` |
| ⏱ [OpenWeatherMap](https://openweathermap.org/api) | запасной источник погоды, если Open-Meteo не ответил | каждые 30 мин | `scripts/v2/weather.py` | PostgreSQL `weather_obs` |
| ⏱ [Telegram @AlmatyJoly](https://t.me/s/AlmatyJoly) | перекрытия улиц в Алматы | каждые 3 часа | `scripts/v2/closures.py` | PostgreSQL `road_closure` |
| [Трудовой кодекс РК](https://adilet.zan.kz/rus/docs/K1500000414), приказы о каникулах и переносах | праздники, переносы выходных, школьные каникулы | раз в год, вручную | `scripts/v2/calendar_kz.py` | `data/v2/calendar.csv` |

## Дороги республиканского значения

| Источник | Что берём | Как часто | Скрипт | Где хранится |
|---|---|---|---|---|
| [Приказ Минтранса от 29.10.2024 № 351](https://zakon.uchet.kz/rus/docs/V2400035307) (перечень к приказу № 315) | 111 дорог, 24 910,91 км: номер, название, длина, область | при изменении | — | `data/roads/republican_roads.csv` |
| [OpenStreetMap, Казахстан (Geofabrik)](https://download.geofabrik.de/asia/kazakhstan.html), ODbL | дороги с официальными номерами (KAZ01, KZ05-03), полосы, покрытие, скорости | вручную, `roads.py build` ~30 с | `scripts/rail/roads.py` | `data/rail/raw/roads.npz` |
| OpenStreetMap, Казахстан | 201 город с областью и населением | вручную | `scripts/rail/places.py cities` | `data/roads/cities.csv` |
| ⏱ [КазАвтоЖол, карта ограничений](https://ru.qaj.kz/maps/) | закрытия и ограничения (тип, причина, геометрия), штормовые предупреждения Казгидромета по областям | раз в час | `scripts/rail/road_status.py` | `data/roads/status.json`, `closures_history.json` |
| КазАвтоЖол, та же карта | 28 платных участков с геометрией, 6 376 км | вручную, `toll.py build` | `scripts/rail/toll.py` | `data/roads/toll_sections.json` |
| [КазАвтоЖол, карта придорожного сервиса](https://www.google.com/maps/d/viewer?mid=11aFToj60yxBdgy4RbyqacfZCdTostrQk) | 1 595 объектов: мотели, стоянки, питание, АЗС, ремонт | вручную | `scripts/rail/places.py facilities` | `data/roads/facilities.json` |
| [Минтранс о ставках (Tengrinews, 14.12.2025)](https://tengrinews.kz/autonews/kakie-dorogi-stanut-platnyimi-v-kazahstane-v-2026-godu-587923/) | ₸ за км по категории дороги и классу машины | при изменении | `scripts/rail/toll.py` (`RATE_KZT_KM`) | в коде |
| [Open-Meteo](https://open-meteo.com/), CC BY 4.0 | почасовая погода на маршруте, до 16 дней | при расчёте, кэш 3 ч | `scripts/rail/route_weather.py` | в памяти API |
| [ПДД РК, п. 10.3](https://kodeksy-kz.com/pdd/10.3.htm), [изменения с 23.11.2025](https://www.nur.kz/society/2311626-pravila-dorozhnogo-dvizheniya-menyayutsya-v-kazahstane/) | разрешённая скорость грузовиков: 90 / 70 / 50 км/ч | при изменении | `scripts/rail/roads.py` | в коде |

## Железная дорога

| Источник | Что берём | Как часто | Скрипт | Где хранится |
|---|---|---|---|---|
| OpenStreetMap, Казахстан (Geofabrik) | сеть путей, 1 104 станции, электрификация | вручную | `scripts/rail/network.py fetch` | `data/rail/raw/osm_*.json` |
| [Бюро национальной статистики](https://stat.gov.kz/) | перевезено грузов и грузооборот по месяцам с 2007 года | раз в месяц, вручную | `scripts/rail/rail_monthly.py fetch` | `data/rail/rail_monthly.csv` |
| [Правила перевозок, приказ № 612](https://old.adilet.zan.kz/rus/docs/V1900019188), прил. 8, пп. 288–294 | предельные сроки: 550 / 330 / 180 км в сутки + 2 суток, контейнерам + 1–2 | при изменении | `scripts/rail/calculator.py` | в коде, запись в `rules.json` |
| [КТЖ о тарифах 2026 года (AgBZ)](https://agbz.kz/v-ktzh-prokommentirovali-novye-tarify-na-uslugi-mzhs/), [Inbusiness](https://inbusiness.kz/ru/last/ktzh-podnimaet-tarify-vtoroj-raz-za-osen) | повышения: МЖС +24%, тяга и вагоны +23,5% | при изменении | `scripts/rail/rules.py` | `data/rail/rules.json` |
| Выручка и грузооборот КТЖ за 2025 год | средняя цена 8,5 ₸ за т·км — **оценка**, ссылки на первоисточник нет | — | `calculator.py` | в коде |

## Цены и законы

| Источник | Что берём | Как часто | Скрипт | Где хранится |
|---|---|---|---|---|
| ⏱ [Бюро нацстатистики, розничные цены](https://stat.gov.kz/ru/industries/economy/prices/spreadsheets/) | индекс цены дизеля | раз в день (файл выходит раз в месяц) | `scripts/rail/fuel.py` | `data/rail/fuel.csv` |
| Законы, приказы, решения акиматов — ссылка в каждой записи | 24 записи: МРП, тарифы, весенние ограничения, запрет в Алматы, режим водителей | при изменении, вручную | `scripts/rail/rules.py` | `data/rail/rules.json` |
| ⏱ [legalacts.egov.kz](https://legalacts.egov.kz/) | проекты НПА о топливе, дорогах, перевозках, ЖД, МРП, выходных: категория «Транспорт» и 6 министерств | раз в день | `scripts/rail/laws.py` | `data/rail/laws.json`, Telegram |
| Рыночная ставка фуры | 600–850 ₸ за км за машину 20 т — **оценка** без официального источника | — | `calculator.py` | в коде |

## Правила доступа

- У карт Яндекса и КазАвтоЖола нет открытого API: читаем то же, что показывает их сайт, с низкой частотой. Карту
  КазАвтоЖола — один запрос в час, как открытие страницы. Если сайт изменится, сборщик запишет ошибку в журнал, а сайт
  покажет последние данные с временем проверки.
- Данные OpenStreetMap — © участники OpenStreetMap, лицензия ODbL. Погода — Open-Meteo.com, CC BY 4.0.
- Ключи и пароли лежат только в `.env` на сервере.
