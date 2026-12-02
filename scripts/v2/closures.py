"""
Road closures from open sources -> closure_post (raw text) -> road_closure (street, edges, dates).

Source: the official Telegram channel of the Almaty city mobility office, read through its public
web preview https://t.me/s/AlmatyJoly (no API key, no login). Posts come in Russian and Kazakh;
only Russian ones are parsed (each announcement is published in both languages).

Parsing is rule based and imperfect by design, so every closure gets a confidence and a status:
'auto' (shown, used by routing if kind = full), 'confirmed' / 'rejected' (set by a person in the UI).
  * dates: "с 23 ноября", "с 7 по 12 ноября", "15 ноября", "с 22 на 23 ноября", "сроком на месяц"
  * daily window: "с 23.00 до 06.00", "в ночное время"
  * kind: lanes / partially / reversible -> partial, otherwise closed / detour -> full
  * streets: text words are matched to road_edge names (Kazakh OSM names are transliterated,
    Russian case endings tolerated); "от X до Y" trims the street to the part between X and Y
    via pgRouting on the street's own edges

    venv/bin/python scripts/v2/closures.py              # fetch latest posts + parse
    venv/bin/python scripts/v2/closures.py --pages 10   # also older posts (first run)
    venv/bin/python scripts/v2/closures.py --file page.html --dry-run   # offline test
"""
from __future__ import annotations

import argparse
import html as htmllib
import re
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime, timedelta, timezone
from difflib import SequenceMatcher

from db import connect

CHANNEL = "AlmatyJoly"
URL = "https://t.me/s/" + CHANNEL
UA = {"User-Agent": "Mozilla/5.0 (compatible; traffic-research)"}
ALMATY = timezone(timedelta(hours=5))
REPARSE_DAYS = 120            # posts younger than this are re-parsed on every run
OPEN_END_DAYS = 60            # "на период строительства" (no end date): assume active this long
MIN_STREET_M = 800            # only streets with at least this much road are matched
ROUTING_MIN_CONF = 0.6        # api.py avoids 'full' closures at least this certain (or confirmed)

MONTHS = {"января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6, "июля": 7,
          "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12}
MONTH_RE = "|".join(MONTHS)
NUM_WORDS = {"один": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6,
             "семь": 7, "десять": 10}
RELEVANT = re.compile(r"перекр|огранич|закро|закрыт|реверс|схем[аеуы] движения|объезд", re.I)
SENT_RELEVANT = re.compile(r"перекр|огранич|закро|закрыт|реверс|схем[аеуы] движения", re.I)  # not "объезд": detours
PARTIAL = re.compile(r"полос|частичн|реверс|сужен", re.I)
KAZ_LETTERS = set("әғқңөұүһі")
TYPE_AVENUE = re.compile(r"проспект|просп|\bпр\b|пр-т|даңғыл", re.I)
TYPE_STREET = re.compile(r"улиц|\bул\b|көше", re.I)
ABBREV = re.compile(r"\b(ул|пр|просп|мкр|г|р-н)\.\s*", re.I)       # "ул. Толе би" -> "ул Толе би"
STOP_KEYS = ("алмат", "казахст", "астан", "метро")   # city/place words, not streets
INTERSECTION = re.compile(r"пересечени|перекрест", re.I)
TYPE_WORDS = {"улица", "проспект", "переулок", "бульвар", "шоссе", "трасса", "тракт", "микрорайон",
              "көшесі", "даңғылы", "жолы", "тас", "тұйығы", "қиылысы", "ст", "мкр", "м-н", "бб"}
SOFT_TOKENS = {"хан", "хана", "би", "батыр", "батыра", "ата", "ана", "улы", "ұлы"}
TRANSLIT = str.maketrans("әөұүқғңһіё", "аоуукгнхие")
TYPE_WORDS = {w.translate(TRANSLIT) for w in TYPE_WORDS}       # compared with norm()-ed words
SOFT_TOKENS = {w.translate(TRANSLIT) for w in SOFT_TOKENS}


# ------------------------------------------------------------------ fetch
@dataclass
class Post:
    post_id: str
    posted_at: datetime | None
    body: str
    url: str


def parse_channel_html(page: str) -> list[Post]:
    posts = []
    for block in page.split('data-post="')[1:]:
        pid = block.split('"', 1)[0]
        m = re.search(r'<div class="tgme_widget_message_text[^"]*"[^>]*>(.*?)</div>', block, re.S)
        if not m:
            continue
        txt = re.sub(r"<br\s*/?>", "\n", m.group(1))
        txt = htmllib.unescape(re.sub(r"<[^>]+>", "", txt)).strip()
        t = re.search(r'<time datetime="([^"]+)"', block)
        posted = datetime.fromisoformat(t.group(1)) if t else None
        posts.append(Post(pid.split("/")[-1], posted, txt, "https://t.me/" + pid))
    return posts


def fetch(pages: int = 1) -> list[Post]:
    out, before = [], None
    for _ in range(pages):
        req = urllib.request.Request(URL + (f"?before={before}" if before else ""), headers=UA)
        with urllib.request.urlopen(req, timeout=20) as r:
            posts = parse_channel_html(r.read().decode("utf-8", "replace"))
        if not posts:
            break
        out += posts
        before = min(int(p.post_id) for p in posts)
        time.sleep(1.5)                                   # be gentle with the public preview
    return out


# ------------------------------------------------------------------ text helpers
def is_russian(text: str) -> bool:
    letters = [c for c in text.lower() if c.isalpha()]
    return bool(letters) and sum(c in KAZ_LETTERS for c in letters) / len(letters) < 0.01


def norm(word: str) -> str:
    return word.lower().translate(TRANSLIT).replace("-", "").strip("«»\"'().,")


def _year_for(month: int, day: int, posted: date) -> date:
    y = posted.year
    d = date(y, month, day)
    if (d - posted).days < -180:                          # "5 января" posted in December
        d = date(y + 1, month, day)
    return d


def parse_dates(text: str, posted: date) -> tuple[date | None, date | None, float]:
    """(starts_on, ends_on, confidence) from the first date expression in the text."""
    t = text.lower()
    tm = r"(?:\d{1,2}[.:]\d{2}\s*(?:ч\.?|час[а-я]*)?\s*)?"            # optional "09:00" before a date
    m = re.search(rf"с {tm}(\d{{1,2}}) ({MONTH_RE})(?: \d{{4}} года)? до {tm}(\d{{1,2}}) ({MONTH_RE})", t)
    if m:                                                 # "с 07:00 10 октября до 23:00 12 октября"
        return (_year_for(MONTHS[m.group(2)], int(m.group(1)), posted),
                _year_for(MONTHS[m.group(4)], int(m.group(3)), posted), 0.9)
    m = re.search(rf"(\d{{1,2}})(?: ({MONTH_RE}))? и (\d{{1,2}}) ({MONTH_RE})", t)
    if m:                                                 # "26 и 27 сентября", "30 сентября и 01 октября"
        m2 = MONTHS[m.group(4)]
        m1 = MONTHS[m.group(2)] if m.group(2) else m2
        return _year_for(m1, int(m.group(1)), posted), _year_for(m2, int(m.group(3)), posted), 0.85
    m = re.search(rf"с (\d{{1,2}})(?: ({MONTH_RE}))? (?:по|на) (\d{{1,2}}) ({MONTH_RE})", t)
    if m:
        m2 = MONTHS[m.group(4)]
        m1 = MONTHS[m.group(2)] if m.group(2) else m2
        if not m.group(2) and int(m.group(1)) > int(m.group(3)):     # "с 29 по 3 ноября" = 29 Oct .. 3 Nov
            m1 = 12 if m2 == 1 else m2 - 1
        return _year_for(m1, int(m.group(1)), posted), _year_for(m2, int(m.group(3)), posted), 0.9
    m = re.search(rf"с (\d{{1,2}}) ({MONTH_RE})", t)
    if m:
        start = _year_for(MONTHS[m.group(2)], int(m.group(1)), posted)
        e = re.search(rf"(?:по|до) (\d{{1,2}}) ({MONTH_RE})", t[m.end():])
        if e:
            return start, _year_for(MONTHS[e.group(2)], int(e.group(1)), posted), 0.9
        d = re.search(r"(?:сроком )?на (\d+|" + "|".join(NUM_WORDS) + r")?\s*(месяц|недел|дн|сут|ноч)", t)
        if d:
            n = NUM_WORDS.get(d.group(1), None) if d.group(1) and not d.group(1).isdigit() else int(d.group(1) or 1)
            unit = {"месяц": 30, "недел": 7, "дн": 1, "сут": 1, "ноч": 1}[d.group(2)]
            return start, start + timedelta(days=n * unit - 1), 0.7
        if "до конца года" in t:
            return start, date(start.year, 12, 31), 0.7
        return start, None, 0.5                           # open end ("на период строительства")
    m = re.search(rf"(\d{{1,2}}) ({MONTH_RE})", t)
    if m:
        d = _year_for(MONTHS[m.group(2)], int(m.group(1)), posted)
        return d, d, 0.8
    return None, None, 0.0


def parse_window(text: str, allow_night: bool = True) -> tuple[dtime | None, dtime | None]:
    """Daily time window. allow_night=False: only explicit times (used per sentence, so that
    "в ночь с 22 на 23" does not override "с 22:00 до 06:00" written in another sentence)."""
    t = text.lower()
    m = re.search(r"с (\d{1,2})[.:](\d{2})(?: час[а-я]*)? до (\d{1,2})[.:](\d{2})", t)
    if m:
        h1, h2 = int(m.group(1)) % 24, int(m.group(3)) % 24
        return dtime(h1, int(m.group(2))), dtime(h2, int(m.group(4)))
    if allow_night and "ночное время" in t or allow_night and re.search(r"\bна ночь\b|\bночью\b|в ночь", t):
        return dtime(23, 0), dtime(6, 0)
    return None, None


# ------------------------------------------------------------------ street matching
@dataclass
class StreetKey:
    key: str                         # normalised main word, e.g. "толе", "абай", "сатпаев"
    kind: str                        # avenue | street | other
    names: list = field(default_factory=list)
    length: float = 0.0


def build_index(conn) -> dict[str, StreetKey]:
    rows = conn.execute("SELECT name, sum(length_m) FROM road_edge WHERE name IS NOT NULL GROUP BY name "
                        "HAVING sum(length_m) >= %s", (MIN_STREET_M,)).fetchall()
    idx: dict[tuple, StreetKey] = {}
    for name, length in rows:
        toks = [norm(w) for w in re.split(r"\s+", re.sub(r"\(.*?\)", "", name)) if w]
        core = [w for w in toks if w and w not in TYPE_WORDS and not w.isdigit()]
        main = [w for w in core if w not in SOFT_TOKENS] or core
        if not main:
            continue
        key = max(main, key=len)
        if len(key) < 4 or key.startswith(("алмат", "казахст")):
            continue
        kind = "avenue" if TYPE_AVENUE.search(name) else "street" if TYPE_STREET.search(name) else "other"
        sk = idx.setdefault((key, kind), StreetKey(key, kind))
        sk.names.append((float(length), name))
        sk.length += float(length)
    for sk in idx.values():                               # longest name first: it is what we display
        sk.names = [n for _, n in sorted(sk.names, reverse=True)]
    return {f"{k[0]}|{k[1]}": v for k, v in idx.items()}


def _stem_match(word: str, key: str) -> bool:
    """Russian case endings: 'абая' ~ 'абай', 'улугбека' ~ 'улыкбек', 'сатпаева' ~ 'сатпаев'."""
    if len(word) < 4 or len(word) > len(key) + 3:
        return False
    if word.startswith(key) or key.startswith(word[:-1]) and len(word) - 1 >= len(key) - 1:
        return True
    # Kazakh vs Russian spelling: "улугбек" ~ "улыкбек" (Ұлықбек), "сатпаев" ~ "сатбаев" (Сәтбаев)
    need = 0.7 if len(key) >= 6 else 0.8
    return word[0] == key[0] and SequenceMatcher(None, word[:len(key)], key).ratio() >= need and len(word) >= len(key) - 1


@dataclass
class Mention:
    pos: int
    best: StreetKey
    cands: list


def find_streets(text: str, index: dict[str, StreetKey]) -> list[Mention]:
    """Street mentions in text order. For one word several streets may fit (e.g. "Алатау" is a
    street and a road): best = by the type word just before it, then by length; all candidates
    are kept so the geometry step can pick the one that actually connects to the from/to streets."""
    found = []
    text = re.sub(r"«[^»]*»|\"[^\"]*\"", lambda q: " " * len(q.group(0)), text)  # «Алатау Жарық Компаниясы»
    for m in re.finditer(r"[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі\-]+", text):
        raw = m.group(0)
        w = norm(raw)
        if len(w) < 4 or w in TYPE_WORDS or not raw[0].isupper() or w.startswith(STOP_KEYS):
            continue
        cands = [sk for sk in index.values() if _stem_match(w, sk.key)]
        if not cands:
            continue
        before = text[max(0, m.start() - 14):m.start()].lower()
        want = "avenue" if TYPE_AVENUE.search(before) else "street" if TYPE_STREET.search(before) else None
        exact = [c for c in cands if w.startswith(c.key)] or cands
        pref = [c for c in exact if c.kind == want] or exact
        best = max(pref, key=lambda c: c.length)
        found.append(Mention(m.start(), best, sorted(cands, key=lambda c: (c is not best, -c.length))))
    return found


# ------------------------------------------------------------------ closures from one post
@dataclass
class Closure:
    street: Mention
    from_street: Mention | None
    to_street: Mention | None
    at_junction: Mention | None       # "на пересечении X и Y": only around the X/Y junction
    starts_on: date | None
    ends_on: date | None
    time_from: dtime | None
    time_to: dtime | None
    kind: str
    confidence: float
    snippet: str


def sentences(body: str) -> list[str]:
    body = ABBREV.sub(lambda m: m.group(1) + " ", body)
    parts = re.split(r"(?<=[.!?])\s+|\n+|\s+-\s+", body)
    return [p.strip(" -•\t") for p in parts if p.strip(" -•\t")]


def parse_post(p: Post, index) -> list[Closure]:
    sents = [s for s in sentences(p.body) if is_russian(s)]   # bilingual posts: Russian part only
    ru = " ".join(sents)
    if not RELEVANT.search(ru):
        return []
    posted = (p.posted_at or datetime.now(timezone.utc)).astimezone(ALMATY).date()
    post_dates = parse_dates(ru, posted)
    post_win = parse_window(ru)
    out: list[Closure] = []
    for sent in sents:
        if re.search(r"объезд", sent, re.I) or not SENT_RELEVANT.search(sent) and not re.search(r"\bот\b.+\bдо\b", sent):
            continue                                      # detour streets are not closed
        ms = find_streets(sent, index)
        if not ms:
            continue
        span = re.search(r"\bот\s+(.{3,80}?)\s+до\s+(.{3,80}?)(?:[.,;:—]|\s+(?:в|на|с|из-за|будет|будут)\s|$)", sent)
        frm = to = junction = None
        if span:
            in_from = [m for m in ms if span.start(1) <= m.pos < span.end(1)]
            in_to = [m for m in ms if span.start(2) <= m.pos < span.end(2)]
            frm, to = (in_from or [None])[0], (in_to or [None])[0]
            main = [m for m in ms if not (span.start(1) <= m.pos < span.end(2))]
        else:
            main = ms
        if INTERSECTION.search(sent) and len(main) >= 2:
            main, junction = main[:1], main[1]
        if not main:
            continue
        d1, d2, dconf = parse_dates(sent, posted)
        if d1 is None or (d2 is None and post_dates[0] == d1 and post_dates[1]):
            d1, d2, dconf = post_dates                    # the end is often in another sentence
        w1, w2 = parse_window(sent, allow_night=False)
        if w1 is None:
            w1, w2 = post_win
        kind = "partial" if PARTIAL.search(sent) and not re.search(r"(обе|все) полос", sent) else "full"
        conf = 0.3 + 0.3 * dconf + (0.25 if (frm and to) or junction else 0)
        for i, m in enumerate(main[:3]):
            out.append(Closure(m, frm if i == 0 else None, to if i == 0 else None, junction if i == 0 else None,
                               d1, d2, w1, w2, kind, round(min(conf, 0.95), 2), sent[:400]))
    # the same street both without and with a "от .. до .." part (title + body): keep the precise ones
    precise = {c.street.best.key for c in out if c.from_street or c.at_junction}
    out = [c for c in out if c.from_street or c.at_junction or c.street.best.key not in precise]
    uniq, seen = [], set()
    for c in out:
        k = (c.street.best.key, c.from_street and c.from_street.best.key, c.to_street and c.to_street.best.key,
             c.at_junction and c.at_junction.best.key, c.time_from)
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return uniq


# ------------------------------------------------------------------ edges of a closure
def _edges(conn, names) -> list[int]:
    return [r[0] for r in conn.execute("SELECT edge_id FROM road_edge WHERE name = ANY(%s)", (names,)).fetchall()]


def _junctions(conn, edges, other_names) -> list[int]:
    return [r[0] for r in conn.execute(
        """SELECT DISTINCT n FROM (SELECT source AS n FROM road_edge WHERE edge_id = ANY(%(e)s)
                                   UNION SELECT target FROM road_edge WHERE edge_id = ANY(%(e)s)) a
           WHERE n IN (SELECT source FROM road_edge WHERE name = ANY(%(o)s)
                       UNION SELECT target FROM road_edge WHERE name = ANY(%(o)s))""",
        {"e": edges, "o": other_names}).fetchall()]


def _between(conn, edges, a_nodes, b_nodes) -> list[int]:
    sql = ("SELECT edge_id AS id, source, target, length_m AS cost FROM road_edge WHERE edge_id IN ("
           + ",".join(map(str, edges)) + ")")
    rows = conn.execute("""WITH p AS (SELECT * FROM pgr_dijkstra(%s, %s::bigint[], %s::bigint[], directed => false)),
                                best AS (SELECT start_vid, end_vid FROM p WHERE edge = -1 ORDER BY agg_cost LIMIT 1)
                           SELECT p.edge FROM p JOIN best USING (start_vid, end_vid) WHERE p.edge > 0""",
                        (sql, a_nodes, b_nodes)).fetchall()
    return [r[0] for r in rows]


def closure_edges(conn, c: Closure) -> tuple[StreetKey, list[int], float]:
    """(street used, closed edges, confidence adjustment).
    from/to found: the part of the street between them (pgRouting on the street's own edges);
    the street candidate that actually connects them wins. Junction: the street's edges at the
    junction node(s). Otherwise the whole street, with lower confidence."""
    if c.from_street and c.to_street:
        for sk in c.street.cands[:4]:
            edges = _edges(conn, sk.names)
            for fa in c.from_street.cands[:3]:
                a = _junctions(conn, edges, fa.names)
                if not a:
                    continue
                for tb in c.to_street.cands[:3]:
                    b = _junctions(conn, edges, tb.names)
                    path = _between(conn, edges, a, b) if b else []
                    if path:
                        c.from_street.best, c.to_street.best = fa, tb
                        return sk, path, 0.0
    if c.at_junction:
        for sk in c.street.cands[:4]:
            edges = _edges(conn, sk.names)
            for jb in c.at_junction.cands[:3]:
                nodes = _junctions(conn, edges, jb.names)
                if nodes:
                    near = [r[0] for r in conn.execute(
                        "SELECT edge_id FROM road_edge WHERE (source = ANY(%(n)s) OR target = ANY(%(n)s)) "
                        "AND name = ANY(%(s)s)", {"n": nodes, "s": sk.names + jb.names}).fetchall()]
                    c.at_junction.best = jb
                    return sk, near, 0.0
    sk = c.street.best
    # bounds were named but could not be located: the whole street is a guess -> keep it below
    # the routing threshold (ROUTING_MIN_CONF) so a long avenue is not closed by mistake
    return sk, _edges(conn, sk.names), -0.25 if (c.from_street or c.at_junction) else -0.1


def parse_with_llm(conn, client, src: str, p: Post, index) -> list[Closure] | None:
    """Claude's reading of the post (closures_llm), cached per post text; None = use the rules."""
    import closures_llm
    if not RELEVANT.search(p.body or ""):
        return []                                         # no closure words at all: nothing to ask
    posted = (p.posted_at or datetime.now(timezone.utc)).astimezone(ALMATY).date()
    try:
        res = closures_llm.cached_or_ask(conn, client, src, p.post_id, p.body, posted)
    except Exception as e:  # noqa: BLE001 — API / network problems: fall back to the rules
        print(f"  llm failed for #{p.post_id}: {type(e).__name__}: {e}"[:200])
        return None
    return None if res is None else closures_llm.to_closures(res, index, find_streets, Closure)


def store(conn, posts: list[Post], dry: bool = False, parser: str = "auto") -> list[dict]:
    index = build_index(conn)
    client = None
    if parser in ("auto", "llm"):
        import closures_llm
        conn.execute(closures_llm.DDL)
        conn.commit()
        if closures_llm.available():
            client = closures_llm._client()
        elif parser == "llm":
            raise SystemExit("ANTHROPIC_API_KEY is not set")
    src = "telegram:" + CHANNEL
    if not dry:
        with conn.cursor() as cur:
            cur.executemany("""INSERT INTO closure_post (source, post_id, posted_at, url, body) VALUES (%s,%s,%s,%s,%s)
                               ON CONFLICT (source, post_id) DO UPDATE SET body = EXCLUDED.body""",
                            [(src, p.post_id, p.posted_at, p.url, p.body) for p in posts])
        conn.commit()
        rows = conn.execute("SELECT post_id, posted_at, body, url FROM closure_post WHERE source = %s AND "
                            "posted_at > now() - %s * interval '1 day'", (src, REPARSE_DAYS)).fetchall()
        posts = [Post(*r) for r in rows]
    result = []
    for p in posts:
        found = parse_with_llm(conn, client, src, p, index) if parser != "rules" else None
        if found is None and parser == "llm":
            continue
        for seq, c in enumerate(parse_post(p, index) if found is None else found):
            sk, edges, dconf = closure_edges(conn, c)
            conf = max(0.05, round(c.confidence + dconf - (0.3 if not edges else 0), 2))
            ends = c.ends_on or (c.starts_on + timedelta(days=OPEN_END_DAYS) if c.starts_on else None)
            result.append({"source": src, "post_id": p.post_id, "seq": seq, "street": sk.names[0],
                           "from_street": c.from_street.best.names[0] if c.from_street else
                           (c.at_junction.best.names[0] if c.at_junction else None),
                           "to_street": c.to_street.best.names[0] if c.to_street else None,
                           "edge_ids": edges, "starts_on": c.starts_on, "ends_on": ends,
                           "time_from": c.time_from, "time_to": c.time_to, "kind": c.kind,
                           "confidence": conf, "snippet": c.snippet})
    if not dry:
        n_per_post: dict[str, int] = {}
        for r in result:
            n_per_post[r["post_id"]] = n_per_post.get(r["post_id"], 0) + 1
        with conn.cursor() as cur:
            for p in posts:                               # a re-parse may yield fewer closures
                cur.execute("DELETE FROM road_closure WHERE source = %s AND post_id = %s AND seq >= %s "
                            "AND status = 'auto'", (src, p.post_id, n_per_post.get(p.post_id, 0)))
            for r in result:
                cur.execute("""INSERT INTO road_closure (source, post_id, seq, street, from_street, to_street, edge_ids,
                                 starts_on, ends_on, time_from, time_to, kind, confidence, snippet)
                               VALUES (%(source)s, %(post_id)s, %(seq)s, %(street)s, %(from_street)s, %(to_street)s,
                                 %(edge_ids)s, %(starts_on)s, %(ends_on)s, %(time_from)s, %(time_to)s, %(kind)s,
                                 %(confidence)s, %(snippet)s)
                               ON CONFLICT (source, post_id, seq) DO UPDATE SET street = EXCLUDED.street,
                                 from_street = EXCLUDED.from_street, to_street = EXCLUDED.to_street,
                                 edge_ids = EXCLUDED.edge_ids, starts_on = EXCLUDED.starts_on, ends_on = EXCLUDED.ends_on,
                                 time_from = EXCLUDED.time_from, time_to = EXCLUDED.time_to, kind = EXCLUDED.kind,
                                 confidence = EXCLUDED.confidence, snippet = EXCLUDED.snippet
                               WHERE road_closure.status = 'auto'""", r)
        conn.commit()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=1, help="channel pages to read (~20 posts each)")
    ap.add_argument("--file", help="parse a saved t.me/s page instead of fetching")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--parser", choices=["auto", "rules", "llm"], default="auto",
                    help="auto = Claude when ANTHROPIC_API_KEY is set (cached per post), else the rules")
    a = ap.parse_args()
    t0 = time.time()
    posts = parse_channel_html(open(a.file, encoding="utf-8").read()) if a.file else fetch(a.pages)
    with connect() as conn:
        res = store(conn, posts, dry=a.dry_run, parser=a.parser)
    for r in res:
        print(f"  #{r['post_id']}.{r['seq']} {r['starts_on']}..{r['ends_on']} {r['time_from'] or ''}-{r['time_to'] or ''} "
              f"{r['kind']:<7} conf {r['confidence']:.2f} {r['street']} [{r['from_street']} -> {r['to_street']}] "
              f"{len(r['edge_ids'])} edges | {r['snippet'][:70]}")
    print(f"closures: {len(posts)} posts read, {len(res)} closures parsed, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
