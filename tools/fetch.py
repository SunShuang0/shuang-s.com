"""Collect real-text excerpts for each lesson.

Sources
  * The Guardian Open Platform (free key, full text, archive since 1999)  -> env GUARDIAN_API_KEY
  * GDELT DOC 2.0 (no key, English-language news and science sites, last 3 months);
    pages are downloaded and the article text is extracted with trafilatura.

Per lesson:
  1. Guardian: a few OR-queries over all lesson words, ranked by relevance
     -> articles that contain MANY lesson words at once.
  2. Guardian: one query per word that still has fewer than TARGET articles.
  3. GDELT: one query per word that is still short, then the pages are fetched.
Every article becomes at most one excerpt per lesson (see excerpt.py).

Results: reader/data/lessons/NN.json and reader/data/index.json.
Progress (which searches are done, URLs already used): tools/state.json.
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.robotparser

import requests

sys.path.insert(0, os.path.dirname(__file__))
from terms import Matcher, build_vocab  # noqa: E402
from excerpt import best_window, words  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
DATA = os.path.join(ROOT, "reader", "data")
VOCAB_TXT = os.path.join(TOOLS, "vocabulary_by_lesson.txt")
STATE = os.path.join(TOOLS, "state.json")

TARGET = 30          # articles wanted per word (reader needs 10 different ones, some words more)
KEEP_MULTI = 25      # passages (2+ lesson words) kept per word
KEEP_SINGLE = 30     # single sentences kept per word
MAX_MULTI = 450      # passages kept per lesson file
STATE_VERSION = 2    # bump to search every lesson word again
GDELT_REFRESH_DAYS = 30
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36 RealEnglishReader/1.0 (personal study)")
SKIP_DOMAINS = re.compile(
    r"(^|\.)(wikipedia\.org|wikimedia\.org|youtube\.com|facebook\.com|twitter\.com|x\.com|"
    r"instagram\.com|tiktok\.com|reddit\.com|msn\.com|yahoo\.com|news\.google\.com|"
    r"theguardian\.com|nytimes\.com|wsj\.com|ft\.com|economist\.com|bloomberg\.com|"
    r"washingtonpost\.com|thetimes\.co\.uk|telegraph\.co\.uk|newyorker\.com|"
    r"theatlantic\.com|businessinsider\.com|scmp\.com|barrons\.com|marketwatch\.com)$")
SOURCE_NAMES = {
    "theconversation.com": "The Conversation", "bbc.co.uk": "BBC", "bbc.com": "BBC",
    "npr.org": "NPR", "apnews.com": "AP News", "reuters.com": "Reuters",
    "sciencedaily.com": "ScienceDaily", "phys.org": "Phys.org", "independent.co.uk": "The Independent",
    "theverge.com": "The Verge", "vox.com": "Vox", "aljazeera.com": "Al Jazeera",
    "abc.net.au": "ABC Australia", "cbc.ca": "CBC", "rte.ie": "RTÉ", "irishtimes.com": "The Irish Times",
    "news.sky.com": "Sky News", "euronews.com": "Euronews", "dw.com": "DW", "nature.com": "Nature",
    "smithsonianmag.com": "Smithsonian", "scientificamerican.com": "Scientific American",
    "newscientist.com": "New Scientist", "popsci.com": "Popular Science", "wired.com": "Wired",
    "eurekalert.org": "EurekAlert!", "medicalxpress.com": "Medical Xpress",
    "techxplore.com": "Tech Xplore", "metro.co.uk": "Metro", "standard.co.uk": "Evening Standard",
    "inews.co.uk": "i News", "manchestereveningnews.co.uk": "Manchester Evening News",
    "nzherald.co.nz": "NZ Herald", "rnz.co.nz": "RNZ", "theglobeandmail.com": "The Globe and Mail",
    "propublica.org": "ProPublica", "grist.org": "Grist", "nasa.gov": "NASA",
}

session = requests.Session()
session.headers["User-Agent"] = UA


def http_get(url, params=None, timeout=25):
    """Single place for network access (tests replace this)."""
    r = session.get(url, params=params, timeout=timeout)
    return r.status_code, r.text


def now():
    return dt.datetime.now(dt.timezone.utc)


def today():
    return now().strftime("%Y-%m-%d")


def h(url):
    u = re.sub(r"[?#].*$", "", url.strip().lower()).rstrip("/")
    u = re.sub(r"^https?://(www\.|amp\.|m\.)?", "", u)
    return hashlib.sha1(u.encode()).hexdigest()[:14]


def load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save_json(path, obj, compact=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        if compact:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def clean_text(t):
    t = t.replace("\r", "")
    t = re.sub(r"[ \t\u00a0]+", " ", t)
    t = re.sub(r" *\n+ *", "\n", t)
    return t.strip()


def looks_english(t):
    w = re.findall(r"[a-z]+", t.lower())
    if len(w) < 80:
        return False
    common = sum(1 for x in w if x in ("the", "and", "of", "to", "a", "in", "is", "that", "it", "was"))
    return common / len(w) > 0.12


class Budget:
    def __init__(self, guardian, gdelt, minutes):
        self.guardian, self.gdelt = guardian, gdelt
        self.deadline = time.time() + minutes * 60
        self.guardian_used = self.gdelt_used = 0
        self.guardian_dead = False

    def time_left(self):
        return time.time() < self.deadline

    def can_guardian(self):
        return not self.guardian_dead and self.guardian_used < self.guardian and self.time_left()

    def can_gdelt(self):
        return self.gdelt_used < self.gdelt and self.time_left()


# ---------------------------------------------------------------- sources
class Guardian:
    URL = "https://content.guardianapis.com/search"

    def __init__(self, key, budget):
        self.key, self.budget, self.last = key, budget, 0.0

    @staticmethod
    def term_query(term, max_alts=5):
        alts = []
        for q in term["queries"][:max_alts]:
            alts.append(" AND ".join('"%s"' % s.replace('"', "") for s in q))
        if len(alts) == 1:
            return alts[0]
        return "(" + " OR ".join("(%s)" % a if " AND " in a else a for a in alts) + ")"

    def search(self, q, page_size=50):
        if not self.key or not self.budget.can_guardian():
            return None
        wait = 1.1 - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        self.last = time.time()
        params = {"q": q, "api-key": self.key, "page-size": page_size, "order-by": "relevance",
                  "show-fields": "bodyText"}
        try:
            code, body = http_get(self.URL, params)
        except requests.RequestException as e:
            print("  guardian error", e)
            return []
        self.budget.guardian_used += 1
        if code == 429:
            print("  guardian: daily limit reached")
            self.budget.guardian_dead = True
            return None
        if code in (401, 403):
            print("  guardian: key rejected (HTTP %d)" % code)
            self.budget.guardian_dead = True
            return None
        if code != 200:
            print("  guardian HTTP", code, body[:200])
            return []
        try:
            res = json.loads(body)["response"].get("results", [])
        except (ValueError, KeyError):
            return []
        out = []
        for r in res:
            if r.get("type") not in (None, "article"):
                continue
            text = (r.get("fields") or {}).get("bodyText") or ""
            out.append({"url": r.get("webUrl", ""), "title": r.get("webTitle", ""),
                        "source": "The Guardian" + (" · " + r["sectionName"] if r.get("sectionName") else ""),
                        "date": (r.get("webPublicationDate") or "")[:10], "text": text})
        return out


class Gdelt:
    URL = "https://api.gdeltproject.org/api/v2/doc/doc"

    def __init__(self, budget):
        self.budget, self.last = budget, 0.0
        self.robots = {}
        self.failures = 0

    @staticmethod
    def term_query(term, max_alts=5):
        alts = []
        for q in term["queries"][:max_alts]:
            segs = []
            for s in q:
                s = s.replace('"', "")
                segs.append('"%s"' % s if " " in s or "-" in s else s)
            alts.append(" ".join(segs))
        if len(alts) == 1:
            core = alts[0]
        else:
            core = "(" + " OR ".join(alts) + ")"
        return core + " sourcelang:english"

    def search(self, q, maxrecords=75):
        params = {"query": q, "mode": "artlist", "maxrecords": maxrecords, "format": "json",
                  "timespan": "3months", "sort": "hybridrel"}
        for attempt in range(3):
            if not self.budget.can_gdelt() or self.failures >= 4:
                return None
            wait = 12 - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                code, body = http_get(self.URL, params)
            except requests.RequestException as e:
                code, body = 0, str(e)
            self.budget.gdelt_used += 1
            if code == 200:
                self.failures = 0
                break
            print("  gdelt problem (%s): %s" % (code, body[:90].strip()))
            time.sleep(30 * (attempt + 1))
        else:
            self.failures += 1
            if self.failures >= 4:
                print("  gdelt keeps refusing; skipping it for the rest of this run")
            return []
        try:
            arts = json.loads(body).get("articles", [])
        except ValueError:
            print("  gdelt:", body[:160].strip())
            return []
        out = []
        for a in arts:
            url = a.get("url", "")
            dom = urllib.parse.urlparse(url).netloc.lower()
            dom = re.sub(r"^www\.", "", dom)
            if not url or SKIP_DOMAINS.search(dom) or (a.get("language") or "English") != "English":
                continue
            sd = a.get("seendate", "")
            date = "%s-%s-%s" % (sd[:4], sd[4:6], sd[6:8]) if len(sd) >= 8 else ""
            out.append({"url": url, "title": a.get("title", ""), "domain": dom, "date": date})
        return out

    def allowed(self, url):
        p = urllib.parse.urlparse(url)
        base = "%s://%s" % (p.scheme, p.netloc)
        if base not in self.robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                code, body = http_get(base + "/robots.txt", timeout=10)
                rp.parse(body.splitlines() if code == 200 else [])
            except Exception:
                rp.parse([])
            self.robots[base] = rp
        return self.robots[base].can_fetch(UA, url)

    def download(self, item):
        import trafilatura
        try:
            if not self.allowed(item["url"]):
                return None
            code, html = http_get(item["url"], timeout=20)
            if code != 200 or not html:
                return None
            text = trafilatura.extract(html, include_comments=False, include_tables=False,
                                       favor_precision=True, deduplicate=True)
        except Exception:
            return None
        if not text:
            return None
        dom = item["domain"]
        name = SOURCE_NAMES.get(dom) or SOURCE_NAMES.get(".".join(dom.split(".")[-2:])) or dom
        return {"url": item["url"], "title": item["title"], "source": name, "date": item["date"],
                "text": text}


# ---------------------------------------------------------------- lesson store
class Store:
    def __init__(self, vocab):
        self.vocab = vocab
        self.terms = {t["id"]: t for t in vocab["terms"]}
        self.lesson_terms = {int(k): [i for i in v if self.terms[i]["kind"] == "term"]
                             for k, v in vocab["lessons"].items()}
        self.term_lessons = {}
        for L, ids in self.lesson_terms.items():
            for i in ids:
                self.term_lessons.setdefault(i, []).append(L)
        self.files = {}
        self.dirty = set()

    def path(self, L):
        return os.path.join(DATA, "lessons", "%03d.json" % L)

    def get(self, L):
        if L not in self.files:
            self.files[L] = load_json(self.path(L), {"lesson": L, "items": []})
        return self.files[L]

    def counts(self, L):
        c = {i: 0 for i in self.lesson_terms[L]}
        for it in self.get(L)["items"]:
            for i in set(m[2] for m in it["m"]):
                if i in c:
                    c[i] += 1
        return c

    def has(self, L, url_hash, fp):
        for it in self.get(L)["items"]:
            if it["h"] == url_hash or it.get("f") == fp:
                return True
        return False

    def add(self, L, item):
        self.get(L)["items"].append(item)
        self.dirty.add(L)

    def prune(self, L):
        lt = set(self.lesson_terms[L])
        items = self.get(L)["items"]
        own = lambda it: set(m[2] for m in it["m"]) & lt
        multi = [it for it in items if len(own(it)) >= 2]
        single = [it for it in items if len(own(it)) == 1]
        multi.sort(key=lambda it: (len(own(it)), it["w"]), reverse=True)
        kept, per = [], {}
        for it in multi:
            k = own(it)
            if len(kept) < MAX_MULTI and any(per.get(i, 0) < KEEP_MULTI for i in k):
                kept.append(it)
                for i in k:
                    per[i] = per.get(i, 0) + 1
        single.sort(key=lambda it: abs(it["w"] - 22))  # normal-length sentences first
        per1 = {}
        for it in single:
            i = next(iter(own(it)))
            if per1.get(i, 0) < KEEP_SINGLE:
                kept.append(it)
                per1[i] = per1.get(i, 0) + 1
        self.get(L)["items"] = kept

    def save(self):
        for L in sorted(self.dirty):
            self.prune(L)
            f = self.get(L)
            f["updated"] = now().isoformat(timespec="seconds")
            save_json(self.path(L), f)
        self.dirty.clear()

    def write_index(self, state):
        idx = {"updated": now().isoformat(timespec="seconds"), "lessons": {}}
        for L in sorted(self.lesson_terms):
            if not os.path.exists(self.path(L)) and L not in self.files:
                continue
            c = self.counts(L)
            idx["lessons"][str(L)] = {
                "items": len(self.get(L)["items"]),
                "terms": len(c),
                "covered10": sum(1 for v in c.values() if v >= 10),
                "covered1": sum(1 for v in c.values() if v >= 1),
                "searched": bool(state["lessons"].get(str(L), {}).get("done")),
            }
        save_json(os.path.join(DATA, "index.json"), idx, compact=False)


def make_item(article, matcher, store, L):
    """Excerpt of one article for lesson L (or None)."""
    text = clean_text(article["text"])
    if words(text) < 60 or not looks_english(text):
        return None
    lt = set(store.lesson_terms[L])
    spans = matcher.find(text)
    if not any(s[2] in lt for s in spans):
        return None
    win = best_window(text, spans, lt)
    if not win:
        return None
    a, b = win
    ex = text[a:b].strip()
    m = [[s, e, i] for s, e, i in matcher.find(ex)]
    if not any(x[2] in lt for x in m):
        return None
    fp = hashlib.sha1(re.sub(r"\W+", "", ex.lower()).encode()).hexdigest()[:12]
    return {"h": h(article["url"]), "f": fp, "u": article["url"], "t": clean_text(article["title"])[:200],
            "s": article["source"], "d": article["date"], "x": ex, "w": words(ex), "m": m}


def consider(article, matcher, store, L, state, also_others=True):
    """Adds the article to lesson L (and to other lessons where it hits >= 3 of their words)."""
    added = 0
    uh = h(article["url"])
    targets = [L]
    if also_others:
        spans = matcher.find(clean_text(article["text"]))
        per = {}
        for _, _, i in spans:
            for L2 in store.term_lessons.get(i, []):
                if L2 != L:
                    per.setdefault(L2, set()).add(i)
        targets += [L2 for L2, s in per.items() if len(s) >= 3]
    for L2 in targets:
        item = make_item(article, matcher, store, L2)
        if item and not store.has(L2, uh, item["f"]):
            store.add(L2, item)
            added += 1
    state["seen"][uh] = 1
    return added


def run_lesson(L, store, matcher, state, guardian, gdelt, verbose=True):
    st = state["lessons"].setdefault(str(L), {"guardian": {}, "gdelt": {}})
    if st.get("v", 1) < STATE_VERSION:  # settings changed: search every word again
        st["guardian"], st["gdelt"], st["v"] = {}, {}, STATE_VERSION
        st.pop("done", None)
    terms = [store.terms[i] for i in store.lesson_terms[L]]
    terms = [t for t in terms if t["queries"]]
    if verbose:
        print("Lesson %d: %d words, %d excerpts so far" % (L, len(terms), len(store.get(L)["items"])))

    # 1. Guardian multi-word queries (relevance ranks articles with many hits first)
    if guardian.key and not st.get("multi"):
        groups = [terms[i:i + 8] for i in range(0, len(terms), 8)]
        ok = True
        for g in groups:
            q = " OR ".join(Guardian.term_query(t, 2) for t in g)
            res = guardian.search(q, 50)
            if res is None:
                ok = False
                break
            for a in res:
                consider(a, matcher, store, L, state)
        if ok:
            st["multi"] = today()
        store.save()

    # 2. Guardian per word
    counts = store.counts(L)
    for t in sorted(terms, key=lambda t: counts.get(t["id"], 0)):
        if not guardian.key or counts.get(t["id"], 0) >= TARGET or str(t["id"]) in st["guardian"]:
            continue
        res = guardian.search(Guardian.term_query(t), 50)
        if res is None:
            break
        n = sum(consider(a, matcher, store, L, state) for a in res)
        st["guardian"][str(t["id"])] = today()
        counts = store.counts(L)
        if verbose:
            print("  guardian %-32s +%d  (now %d)" % (t["label"][:32], n, counts.get(t["id"], 0)))
    store.save()

    # 3. GDELT per word that is still short (re-searched monthly: GDELT covers the last 3 months)
    counts = store.counts(L)
    limit_day = (now() - dt.timedelta(days=GDELT_REFRESH_DAYS)).strftime("%Y-%m-%d")
    pending_gdelt = False
    for t in sorted(terms, key=lambda t: counts.get(t["id"], 0)):
        if counts.get(t["id"], 0) >= TARGET:
            continue
        last = st["gdelt"].get(str(t["id"]))
        if last and last > limit_day:
            continue
        if not gdelt.budget.can_gdelt():
            pending_gdelt = True
            break
        found = gdelt.search(Gdelt.term_query(t))
        if found is None:
            pending_gdelt = True
            break
        fresh = [a for a in found if h(a["url"]) not in state["seen"]][:25]
        n = 0
        with cf.ThreadPoolExecutor(8) as ex:
            for art in ex.map(gdelt.download, fresh):
                if art:
                    n += consider(art, matcher, store, L, state)
                    if store.counts(L).get(t["id"], 0) >= TARGET:
                        break
        for a in fresh:
            state["seen"][h(a["url"])] = 1
        st["gdelt"][str(t["id"])] = today()
        counts = store.counts(L)
        if verbose:
            print("  gdelt    %-32s +%d  (now %d)" % (t["label"][:32], n, counts.get(t["id"], 0)))
        store.save()
    store.save()
    need_guardian = guardian.key and (not st.get("multi") or any(
        counts.get(t["id"], 0) < TARGET and str(t["id"]) not in st["guardian"] for t in terms))
    if not need_guardian:  # GDELT is a bonus: it is retried monthly, it never blocks a lesson
        st["done"] = today()
    return st.get("done")


def lesson_order(all_lessons, start):
    a = sorted(all_lessons)
    return [L for L in a if L >= start] + [L for L in a if L < start]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lessons", default="", help="e.g. 5,6,7 (default: priority order)")
    ap.add_argument("--start", type=int, default=None, help="lesson to start from")
    ap.add_argument("--guardian-budget", type=int, default=450)
    ap.add_argument("--gdelt-budget", type=int, default=400)
    ap.add_argument("--minutes", type=float, default=300)
    ap.add_argument("--max-lessons", type=int, default=101)
    args = ap.parse_args(argv)

    vocab = build_vocab(VOCAB_TXT)
    save_json(os.path.join(DATA, "vocab.json"), {
        "terms": [{k: t[k] for k in ("id", "label", "kind", "lessons")} for t in vocab["terms"]],
        "lessons": vocab["lessons"]})
    config = load_json(os.path.join(TOOLS, "config.json"), {"start_lesson": 1})
    state = load_json(STATE, {"seen": {}, "lessons": {}})
    budget = Budget(args.guardian_budget, args.gdelt_budget, args.minutes)
    key = os.environ.get("GUARDIAN_API_KEY", "").strip()
    if not key:
        print("No GUARDIAN_API_KEY: using GDELT only.")
    guardian, gdelt = Guardian(key, budget), Gdelt(budget)
    matcher = Matcher(vocab)
    store = Store(vocab)

    if args.lessons:
        order = [int(x) for x in re.split(r"[,\s]+", args.lessons) if x]
    else:
        order = [L for L in lesson_order(store.lesson_terms, args.start or config.get("start_lesson", 1))
                 if not state["lessons"].get(str(L), {}).get("done")]
        # lessons finished earlier get a monthly GDELT refresh for their thin words
        order += [L for L in lesson_order(store.lesson_terms, args.start or config.get("start_lesson", 1))
                  if L not in order]
    done = 0
    for L in order[: args.max_lessons]:
        if not budget.time_left() or (not budget.can_guardian() and not budget.can_gdelt()):
            break
        run_lesson(L, store, matcher, state, guardian, gdelt)
        done += 1
        save_json(STATE, state)
    store.save()
    store.write_index(state)
    save_json(STATE, state)
    print("Finished %d lesson(s). Guardian calls: %d, GDELT calls: %d"
          % (done, budget.guardian_used, budget.gdelt_used))


if __name__ == "__main__":
    main()
