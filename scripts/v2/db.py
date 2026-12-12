"""DB connection helper. Settings via env (or .env): PG_HOST, PG_PORT, PG_DB, PG_USER, PG_PASSWORD.

One process works with one city's database (PG_DB) — except the API, which serves every city:
it sets the city of each request (use_city, from ?city=) and connect() then opens that city's
database: PG_DB for the process's own city (env CITY, Almaty by default), else PG_DB_<CITY> or
traffic_<city> (e.g. traffic_astana). Only cities listed in city.CITIES are accepted.

A second model of a city keeps its forecasts in a schema of its own (MODELS: "own" = the city's
own model next to the transferred one in public). use_model / ?model= put that schema first in
the search_path, so the same SQL ("FROM forecast") reads or writes that model's tables and finds
everything else (roads, observations, weather) in public.
"""
from __future__ import annotations

import contextvars
import os

import psycopg

from city import CITIES, CITY
from common import ROOT

_request_city: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_city", default=None)
_request_model: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_model", default=None)
MODELS = {"own": "the city's own model (trained on its own data), next to another city's in public"}


def _load_dotenv():
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def current_city() -> str:
    return _request_city.get() or CITY


def use_city(city: str | None):
    """Make connect() open this city's database in the current context; returns a reset token."""
    if city is not None and city not in CITIES:
        raise ValueError(f"unknown city {city!r}")
    return _request_city.set(city)


def reset_city(token) -> None:
    _request_city.reset(token)


def current_model() -> str | None:
    return _request_model.get()


def use_model(model: str | None):
    """Make connect() read / write this model's forecast tables (its schema) in the current context."""
    if model is not None and model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    return _request_model.set(model)


def reset_model(token) -> None:
    _request_model.reset(token)


def db_name(city: str | None = None) -> str:
    city = city or current_city()
    if city == CITY:
        return os.getenv("PG_DB", "traffic")
    return os.getenv(f"PG_DB_{city.upper()}", f"traffic_{city}")


def connect(city: str | None = None) -> psycopg.Connection:
    _load_dotenv()
    model = current_model()
    return psycopg.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=int(os.getenv("PG_PORT", "5442")),
        dbname=db_name(city),
        user=os.getenv("PG_USER", "traffic"),
        password=os.getenv("PG_PASSWORD", "traffic_dev_only"),
        # a schema missing in this database is skipped by Postgres: then it is all public
        **({"options": f"-c search_path={model},public"} if model else {}),
    )
