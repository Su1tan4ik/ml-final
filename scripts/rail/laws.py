"""
Draft laws and orders that may change freight costs or road load: fuel prices and excises, toll roads,
road rules and weight limits, rail tariffs. Source: the public discussion portal legalacts.egov.kz
(every draft of a law, government decree or ministry order is posted there before adoption).

Each run walks the newest drafts (the list is newest first, 5 a page) until it meets only already
known ones, keeps those whose title matches a topic below, stores them in data/rail/laws.json and
sends the new ones to Telegram (notify.send; silent without TG_*). A draft is not a decision: the
calculator does not change prices from it, the list is there for a person to read.

    python laws.py                 # new drafts -> laws.json (+ Telegram)
    python laws.py --pages 40      # look further back (first run)
    python laws.py --dry-run
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from http.cookiejar import CookieJar
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAWS = ROOT / "data" / "rail" / "laws.json"
BASE = "https://legalacts.egov.kz"
ALMATY = timezone(timedelta(hours=5))
DEFAULT_PAGES = 15                 # ~75 newest drafts: 2-3 days at ~25 a day
KEEP_DAYS = 180

# topic -> title patterns (lower case, Russian; titles only — the portal's own search also matches
# the text, so it returns district budgets for "бензин"). Checked on its search results 14.12.2026:
# fuel excise / price caps / oil products, toll sections "на платной основе", heavy-vehicle permits,
# freight rules; not caught: district budgets, passenger fares, a street named Железнодорожная.
# On ~1000 drafts (to 14.12.2026) 1 hit: retail price caps on oil products ("предельные цены" alone
# also caught medicine price caps, so the fuel topic needs a fuel word).
TOPICS = {
    "топливо": [r"бензин", r"дизельн", r"нефтепродукт", r"горюче-смазочн", r"\bгсм\b", r"моторн\w* топлив"],
    "платные дороги": [r"на платной основе", r"платн\w* (автомобильн\w* )?дорог", r"взимани\w* плат",
                       r"плат\w* за проезд"],
    "дороги и движение": [r"тяжеловесн", r"крупногабаритн", r"весогабарит", r"дорожн\w* движени",
                          r"автомобильн\w* дорог\w*(?: общего пользования)? республиканского значения"],
    "перевозки грузов": [r"перевоз\w* (?:пассажиров и )?груз", r"грузов\w* перевоз", r"транзит", r"логистик",
                         r"экспедир", r"вывоз\w* нефтепродукт"],
    "железная дорога": [r"железнодорожн\w* (?:транспорт|перевоз|пут|сет|станц)", r"магистральн\w* железнодорожн",
                        r"\bвагон", r"\bктж\b", r"тариф\w* .{0,60}железнодорожн"],
}
EXCLUDE = [r"социальн\w* (?:поддержк|помощ)", r"специалист\w* государственн", r"\bбюджет", r"переименовани",
           r"топливно-энергетическ"]


def _opener():
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
    op.addheaders = [("User-Agent", "Mozilla/5.0"), ("Accept-Language", "ru")]
    op.open(f"{BASE}/application/changelang?lang=ru", timeout=60).read()      # Russian titles
    return op


def _page(op, pg: int, tries: int = 3) -> str | None:
    """One list page; the portal is slow at times (1.3 MB a page): retries, None if it stays down."""
    for k in range(tries):
        try:
            return op.open(f"{BASE}/list?page={pg}", timeout=90).read().decode("utf-8", "replace")
        except OSError as e:                      # timeouts, resets, HTTP errors
            print(f"  page {pg}: {type(e).__name__} ({k + 1}/{tries})", flush=True)
            time.sleep(10 * (k + 1))
    return None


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


def load() -> dict:
    """{"seen": ids already looked at (matching or not), "drafts": the matching drafts, newest first}"""
    return json.loads(LAWS.read_text()) if LAWS.exists() else {"seen": [], "drafts": []}


def run(pages: int = DEFAULT_PAGES, dry_run: bool = False) -> list[dict]:
    state = load()
    old = state["drafts"]
    known = set(state["seen"]) | {d["id"] for d in old}
    seen_all = set(known)
    op = _opener()
    new, quiet = [], 0
    for pg in range(1, pages + 1):
        page = _page(op, pg)
        if page is None:                          # keep what was found; the next run goes on from there
            break
        drafts = parse_page(page)
        if not drafts:
            break
        fresh = [d for d in drafts if d["id"] not in seen_all]
        seen_all |= {d["id"] for d in drafts}
        for d in fresh:
            tp = topics(d["title"])
            if tp:
                new.append({**d, "topics": tp, "found_at": datetime.now(ALMATY).strftime("%Y-%m-%d %H:%M")})
        quiet = 0 if fresh else quiet + 1
        if quiet >= 2 and known:                  # two pages of known drafts: caught up
            break
        time.sleep(1)
    cutoff = (datetime.now(ALMATY) - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
    keep = [d for d in old if d.get("found_at", "") >= cutoff]
    rows = sorted(new + keep, key=lambda d: d["id"], reverse=True)
    if not dry_run:
        LAWS.parent.mkdir(parents=True, exist_ok=True)
        LAWS.write_text(json.dumps({"seen": sorted(seen_all)[-3000:], "drafts": rows}, ensure_ascii=False, indent=1))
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
    ap.add_argument("--pages", type=int, default=DEFAULT_PAGES)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-notify", action="store_true")
    a = ap.parse_args()
    new = run(a.pages, a.dry_run)
    print(f"laws: {len(new)} new matching drafts")
    for d in new:
        print(f"  {d['id']} [{', '.join(d['topics'])}] {d['title'][:150]} | {d['org']} | до {d['deadline']}")
    if not a.dry_run and not a.no_notify:
        notify(new)


if __name__ == "__main__":
    main()
