"""
Road-closure posts parsed by Claude instead of regular expressions.

The rule parser (closures.parse_post) is fragile on free-form announcements: 84 of its first 100
closures got a low confidence. Here Claude reads the post and returns strict JSON (structured
outputs): which streets are closed, the "from ... to ..." section or the junction, dates, daily
hours, full / partial, and which streets are only the detour. Matching street names to the road
graph and cutting the section stay in closures.py (unchanged, tested).

Each post is sent once: the result is cached in `closure_llm` by post and text hash, so the
3-hourly channel read does not call the API again. Without ANTHROPIC_API_KEY (or on an API error)
closures.py falls back to the rule parser.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import date, datetime, time as dtime, timezone

MODEL = "claude-opus-5-5"

SYSTEM = """You extract road closures from announcements of the Almaty city mobility office (Telegram).
Posts are usually in Russian and Kazakh with the same content; read both, report each closure once.

Report only streets where traffic is restricted: fully closed or narrowed (lanes closed, partially
closed, reversible lanes). Streets named as the detour ("объезд", "движение будет организовано по")
are not closed — never report them as closures. Posts that announce no closure (accidents already
cleared, general news, public transport changes only) have an empty list.

For each closure:
- street: the closed street's name as written in the post, nominative case, without the type word
  ("Толе би", "Абая", "Достык"); street_type: "avenue" for проспект / даңғылы, "street" for
  улица / көшесі, otherwise "other".
- from_street / to_street: the section ("от ул. X до ул. Y" / "на участке от X до Y"), same naming;
  empty strings if the whole street or no section is given.
- at_junction_with: the cross street when only a junction is closed ("на пересечении X и Y"), else "".
- starts_on / ends_on: ISO dates (YYYY-MM-DD). Resolve the year from the post date; a range "с 7 по
  12 ноября" gives both; a single day gives the same date twice; "до конца года", "на месяц" etc. give
  the computed end; unknown end gives "".
- time_from / time_to: daily window "HH:MM" when the closure only holds at certain hours (overnight
  windows like 23:00-06:00 are fine); "" when it holds all day.
- kind: "partial" for lane / partial / reversible restrictions, otherwise "full".
- evidence: the shortest phrase from the post that states this closure (max 200 characters)."""

SCHEMA = {
    "type": "object",
    "properties": {
        "closures": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "street": {"type": "string"},
                    "street_type": {"type": "string", "enum": ["avenue", "street", "other"]},
                    "from_street": {"type": "string"},
                    "to_street": {"type": "string"},
                    "at_junction_with": {"type": "string"},
                    "starts_on": {"type": "string"},
                    "ends_on": {"type": "string"},
                    "time_from": {"type": "string"},
                    "time_to": {"type": "string"},
                    "kind": {"type": "string", "enum": ["full", "partial"]},
                    "evidence": {"type": "string"},
                },
                "required": ["street", "street_type", "from_street", "to_street", "at_junction_with",
                             "starts_on", "ends_on", "time_from", "time_to", "kind", "evidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["closures"],
    "additionalProperties": False,
}

DDL = """CREATE TABLE IF NOT EXISTS closure_llm (
    source     text NOT NULL,
    post_id    text NOT NULL,
    body_hash  text NOT NULL,
    model      text NOT NULL,
    result     jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (source, post_id, body_hash)
)"""


def available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def _client():
    import anthropic
    return anthropic.Anthropic(max_retries=3)


def ask_claude(client, body: str, posted: date) -> dict | None:
    """Claude's structured reading of one post, or None if it declined / failed to answer."""
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=8000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                      # a declined request is retried on a fallback model
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        system=SYSTEM,
        messages=[{"role": "user", "content": f"Post date (Almaty): {posted.isoformat()}\n\n{body}"}],
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        return None
    text = next((b.text for b in response.content if b.type == "text"), None)
    return json.loads(text) if text else None


def cached_or_ask(conn, client, source: str, post_id: str, body: str, posted: date) -> dict | None:
    h = hashlib.sha256(body.encode()).hexdigest()[:16]
    row = conn.execute("SELECT result FROM closure_llm WHERE source = %s AND post_id = %s AND body_hash = %s",
                       (source, post_id, h)).fetchone()
    if row:
        return row[0]
    if client is None:
        return None
    result = ask_claude(client, body, posted)
    if result is not None:
        conn.execute("""INSERT INTO closure_llm (source, post_id, body_hash, model, result) VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT DO NOTHING""", (source, post_id, h, MODEL, json.dumps(result, ensure_ascii=False)))
        conn.commit()
    return result


def _date(s: str) -> date | None:
    try:
        return date.fromisoformat(s) if s else None
    except ValueError:
        return None


def _time(s: str) -> dtime | None:
    try:
        return dtime.fromisoformat(s) if s else None
    except ValueError:
        return None


def to_closures(result: dict, index, find_streets, Closure) -> list:
    """Claude's JSON -> closures.Closure objects with street mentions matched to the road graph
    (closures.find_streets, given a type word so "проспект Абая" prefers the avenue)."""
    type_word = {"avenue": "проспект", "street": "улица", "other": ""}

    def mention(name: str, kind: str = "other"):
        if not name:
            return None
        name = name.strip()
        ms = find_streets(f"{type_word.get(kind, '')} {name[:1].upper()}{name[1:]}".strip(), index)
        return ms[0] if ms else None

    out = []
    for c in result.get("closures", []):
        main = mention(c["street"], c["street_type"])
        if main is None:
            continue
        frm, to = mention(c["from_street"]), mention(c["to_street"])
        junction = mention(c["at_junction_with"])
        d1, d2 = _date(c["starts_on"]), _date(c["ends_on"])
        # Claude reads the post itself; what stays uncertain is mostly the match to the road graph
        conf = 0.55 + (0.25 if (frm and to) or junction else 0) + (0.1 if d1 else 0)
        out.append(Closure(main, frm if frm and to else None, to if frm and to else None, junction,
                           d1, d2 or d1, _time(c["time_from"]), _time(c["time_to"]), c["kind"],
                           round(min(conf, 0.95), 2), (c.get("evidence") or "")[:400]))
    return out
