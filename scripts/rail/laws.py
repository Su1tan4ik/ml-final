"""
Draft laws and orders that may change freight costs or road load: fuel prices and excises, toll roads, road rules
and weight limits, rail tariffs, the MRP, moved days off. Source: the public discussion portal legalacts.egov.kz
(every draft of a law, government decree or ministry order is posted there before adoption).

Each run reads the portal's lists of the transport category and of the ministries below to their end (open
discussions, up to 7 short pages each), keeps the drafts whose title matches a topic, stores them in
data/rail/laws.json and sends the new ones to Telegram (notify.send; silent without TG_*). The common list of all
drafts is no use for this: it is sorted by id, and a draft is often published days after it got its id, so it
appears ten and more pages deep.
A draft is not a decision: the calculator does not change prices from it, the list is there for a person to read.

    python laws.py                 # new drafts -> laws.json (+ Telegram)
    python laws.py --search        # once: also the drafts of the last 12 months whose discussion is over
    python laws.py --dry-run
"""
from __future__ import annotations

import argparse
import gzip
import html
import http.client
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from http.cookiejar import CookieJar
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAWS = ROOT / "data" / "rail" / "laws.json"
BASE = "https://legalacts.egov.kz"
ALMATY = timezone(timedelta(hours=5))
KEEP_DAYS = 365                    # drafts published earlier are dropped: adopted or forgotten by then
# ids of the portal's own search form, 25.12.2026
LISTS = {"Транспорт и коммуникации": {"categoryId": 806},           # every author, the akimats too (truck bans)
         "Министерство транспорта": {"governmentId": 814},
         "Министерство энергетики": {"governmentId": 940},           # fuel prices
         "Министерство финансов": {"governmentId": 867},             # excises, the budget
         "Министерство национальной экономики": {"governmentId": 776},   # the MRP, tariffs
         "Министерство внутренних дел": {"governmentId": 670},       # road rules
         "Министерство труда": {"governmentId": 1733738}}            # moved days off
LIST_PAGES = 10
TIMEOUT, TRIES = 20, 4             # a page takes 1-4 s, but some requests hang (25.12.2026: 4 of 14, from two addresses,
                                   # no answer in 60 s either): do not wait long, ask again
MAX_FAILS = 3                      # pages that did not load: the portal is down, leave the rest for tomorrow
# --search: words for the portal's search, which looks in closed discussions too (results by relevance, all years)
SEARCH = ("на платной основе", "тяжеловесных", "дизельного топлива", "нефтепродуктов", "железнодорожного транспорта",
          "железнодорожной сети", "перевозок грузов", "автомобильных дорог")
SEARCH_PAGES = 5

# topic -> title patterns (lower case, Russian; titles only — the portal's own search also matches the text, so it
# returns district budgets for "бензин"). Checked 25.12.2026 on the 18 titles the first version of these patterns
# caught in 12 months of drafts: 11 are kept (excises, export duties on fuel, orders 612 and 546, road rules, transit),
# dropped are paid courses, air navigation charges, uniforms, tax secrecy, passenger rules, an import ban on wheat.
TOPICS = {
    "топливо": [r"бензин", r"дизельн", r"нефтепродукт", r"горюче-смазочн", r"\bгсм\b", r"моторн\w* топлив"],
    "платные дороги": [r"дорог.{0,250}на платной основе", r"платн\w* (автомобильн\w* )?дорог",
                       r"взимани\w* плат.{0,80}(?:дорог|проезд)", r"плат\w* за проезд"],
    "дороги и движение": [r"тяжеловесн", r"крупногабаритн", r"весогабарит", r"дорожн\w* движени",
                          r"автомобильн\w* дорог\w*(?: общего пользования)? республиканского значения"],
    "перевозки грузов": [r"перевоз\w* (?:пассажиров и )?груз", r"грузов\w* перевоз", r"транзит", r"логистик",
                         r"экспедир", r"вывоз\w* нефтепродукт", r"транспортн\w* накладн", r"накладн\w* на товар"],
    "железная дорога": [r"железнодорожн\w* (?:транспорт|перевоз|пут|сет|станц)", r"магистральн\w* железнодорожн",
                        r"\bвагон", r"\bктж\b", r"тариф\w* .{0,60}железнодорожн"],
    "МРП": [r"^\W*(?:проект закона\W+(?:республики казахстан\W+)?)?о республиканском бюджете на"],
    "выходные дни": [r"перенос\w* (?:дн\w+ отдыха|выходн)"],
}
EXCLUDE = [r"социальн\w* (?:поддержк|помощ)", r"специалист\w* государственн", r"(?<!республиканском )\bбюджет",
           r"переименовани", r"топливно-энергетическ", r"профессиональн\w* стандарт", r"натуральн\w* норм",
           r"налогов\w* тайн", r"расследовани", r"запрет\w* на ввоз",
           r"^(?!.*\bгруз(?!обагаж)).*пассажир"]                    # passengers only, no freight in the title


def _get(op, url: str, label) -> bytes | None:
    """An answer of the portal, compressed (a list page is 86 KB instead of 1.2 MB); None if it stays silent."""
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
    for k in range(TRIES):
        try:
            with op.open(req, timeout=TIMEOUT) as r:
                body = r.read()
                return gzip.decompress(body) if r.headers.get("Content-Encoding") == "gzip" else body
        except (OSError, EOFError, http.client.HTTPException) as e:     # timeouts, resets, HTTP errors, a cut page
            print(f"  {label}: {type(e).__name__} ({k + 1}/{TRIES})", flush=True)
            if k + 1 < TRIES:
                time.sleep(5 * (k + 1))
    return None


def _opener():
    """A session that gets Russian titles (the topics are Russian words); None if the portal is down."""
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
    op.addheaders = [("User-Agent", "Mozilla/5.0"), ("Accept-Language", "ru")]
    return None if _get(op, f"{BASE}/application/changelang?lang=ru", "language") is None else op


def _page(op, query: dict) -> str | None:
    """One page of a list or of the search."""
    body = _get(op, f"{BASE}/list?{urllib.parse.urlencode(query)}", query)
    return None if body is None else body.decode("utf-8", "replace")


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " | ", fragment))).strip()


def parse_page(page: str) -> list[dict]:
    """Drafts on one list page: id, title, type, organisation, created, discussion deadline."""
    out, seen = [], set()
    for m in re.finditer(r'<a[^>]+href="/npa/view\?id=(\d+)"[^>]*>(.*?)</a>', page, re.S):
        i = m.group(1)
        title = _text(m.group(2)).strip(" |")
        if i in seen or len(title) < 15:          # the second link of a card ("Подробнее")
            continue
        seen.add(i)
        card = _text(page[m.end():m.end() + 4000])
        get = lambda label: (re.search(label + r": \| ([^|]+)", card) or [None, ""])[1].strip()   # noqa: E731
        org = re.search(r"\| (\d+) \| \| ([^|]{3,120}?) \|", card)
        out.append({"id": int(i), "title": title, "type": get("Тип НПА"), "created": get("Дата создания"),
                    "deadline": get("Публичное обсуждение до"), "org": org.group(2).strip() if org else "",
                    "url": f"{BASE}/npa/view?id={i}"})
    return out


def topics(title: str) -> list[str]:
    t = title.lower()
    if any(re.search(p, t) for p in EXCLUDE):
        return []
    return [k for k, pats in TOPICS.items() if any(re.search(p, t) for p in pats)]


def load() -> list[dict]:
    """The matching drafts found so far, newest first."""
    return json.loads(LAWS.read_text())["drafts"] if LAWS.exists() else []


def published(d: dict) -> str:
    """Date of a draft as YYYY-MM-DD (the portal writes 25/12/2026), or the day we found it."""
    m = re.match(r"(\d{2})/(\d{2})/(\d{4})", d.get("created") or "")
    return f"{m[3]}-{m[2]}-{m[1]}" if m else d.get("found_at", "")[:10]


def merge(old: list[dict], drafts: list[dict], now: datetime) -> tuple[list[dict], list[dict]]:
    """(all matching drafts of the last KEEP_DAYS, the new ones among them), newest first. The topics are worked out
    again for the stored ones, so a corrected pattern also cleans the list."""
    cutoff = (now - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
    found = {d["id"]: d["found_at"] for d in old}
    rows = {}
    for d in [*old, *drafts]:                     # a known draft read again: its deadline may have moved
        tp = topics(d["title"])
        d = {**d, "topics": tp, "found_at": found.get(d["id"], now.strftime("%Y-%m-%d %H:%M"))}
        if tp and published(d) >= cutoff:
            rows[d["id"]] = d
    out = sorted(rows.values(), key=lambda d: (published(d), d["id"]), reverse=True)
    return out, [d for d in out if d["id"] not in found]


def fetch(queries: list[dict], pages: int) -> list[dict]:
    """Drafts of each query, page by page until an empty page or one with nothing of the last KEEP_DAYS (lists only:
    the search is not sorted by date)."""
    cutoff = (datetime.now(ALMATY) - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
    op, out, fails = _opener(), [], 0
    if op is None:
        print("  the portal does not answer, stopped", flush=True)
        return out
    for q in queries:
        for pg in range(1, pages + 1):
            page = _page(op, {**q, "page": pg})
            if page is None:
                fails += 1
                if fails >= MAX_FAILS:
                    print("  the portal does not answer, stopped", flush=True)
                    return out
                break
            drafts = parse_page(page)
            out += drafts
            if not drafts or ("searchValue" not in q and all(published(d) < cutoff for d in drafts)):
                break
            time.sleep(1)
    return out


def run(search: bool = False, dry_run: bool = False) -> list[dict]:
    drafts = fetch([{"searchValue": w} for w in SEARCH], SEARCH_PAGES) if search else fetch([*LISTS.values()], LIST_PAGES)
    rows, new = merge(load(), drafts, datetime.now(ALMATY))
    if drafts and not dry_run:                    # nothing read = no check: the file keeps the time of the last one
        LAWS.parent.mkdir(parents=True, exist_ok=True)
        tmp = LAWS.with_suffix(".tmp")
        tmp.write_text(json.dumps({"drafts": rows}, ensure_ascii=False, indent=1))
        tmp.replace(LAWS)
    print(f"laws: {len(drafts)} drafts read, {len(new)} new on our topics, {len(rows)} kept")
    return new


def notify(new: list[dict]) -> None:
    if not new:
        return
    sys.path.insert(0, str(ROOT / "scripts" / "v2"))
    from notify import send
    lines = [f"• [{', '.join(d['topics'])}] {d['title'][:220]}\n  {d['org']}; обсуждение до {d['deadline']}\n  {d['url']}"
             for d in new[:10]]
    send("📜 Новые проекты НПА (топливо, дороги, перевозки):\n" + "\n".join(lines)
         + (f"\n… и ещё {len(new) - 10}" if len(new) > 10 else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true", help="closed discussions of the last 12 months, no Telegram")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-notify", action="store_true")
    a = ap.parse_args()
    new = run(a.search, a.dry_run)
    for d in new:
        print(f"  {d['id']} {published(d)} [{', '.join(d['topics'])}] {d['title'][:150]} | {d['org']} | до {d['deadline']}")
    if not (a.dry_run or a.no_notify or a.search):
        notify(new)


if __name__ == "__main__":
    main()
