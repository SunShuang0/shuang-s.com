"""Vocabulary parsing and matching rules.

Turns each line of vocabulary_by_lesson.txt into a term with:
  - a regular expression that also accepts inflected forms
    (met the deadline, took the initiative, stuck in a bit of a rut is NOT matched,
     but "stuck in a rut", "stuck in ruts", "sticking in a rut" are),
  - British/American spelling variants (memorise/memorize, colour/color ...),
  - slots for your/yourself/someone/something,
  - search queries for the news APIs.
"""
import json
import re
from functools import lru_cache

try:
    from lemminflect import getAllInflections, getAllLemmas
except ImportError:  # still works, just without irregular forms
    getAllInflections = getAllLemmas = None

WORD = r"[\w'’-]+"
POSS = r"(?:my|your|his|her|its|our|their|one['’]s|[\w-]+['’]s?)"
REFL = r"(?:myself|yourself|himself|herself|itself|ourselves|yourselves|themselves|oneself)"
DET = r"(?:a|an|the|this|that|these|those|my|your|his|her|its|our|their|one['’]s|some|any|no)"
WILD = WORD + r"(?:\s+" + WORD + r"){0,2}"          # someone / something
GEN = r"(?:" + WORD + r"\s+){0,2}" + POSS          # someone's
OPT_WORDS = r"(?:\s+" + WORD + r"){0,3}"           # (a cheque), (label) ...

PLACEHOLDERS = {"someone", "somebody", "something", "sb", "sth", "someone's", "somebody's",
                "something's", "someone’s", "somebody’s", "something’s"}
POSS_WORDS = {"your", "one's"}
REFL_WORDS = {"yourself", "oneself"}
ARTICLES = {"a", "an", "the"}
PARTICLES = {"in", "for", "to", "with", "on", "from", "away", "out", "up", "against", "of", "at"}
OPTIONAL_TRAILING = {"section", "flat", "computer", "newspaper", "degree", "student", "verb", "label"}
FUNCTION = {"a", "an", "the", "in", "on", "at", "by", "for", "of", "to", "with", "under", "over",
            "off", "out", "up", "as", "all", "no", "not", "what", "what's", "it's", "i", "i'm",
            "i've", "you", "you've", "this", "that", "that's", "once", "till", "since", "never",
            "nothing", "so", "more", "less", "or", "and", "if", "now", "it"}
# A first word counts as a verb when the next word shows a verb phrase (meet *a* deadline,
# knock *off*, boost *your* confidence) or when it is one of these common phrase verbs.
PHRASE_VERBS = set("""be have get go make take give put keep set come do break bring run turn fall
hit talk feel float walk grab count split say jump sound beep change escape seek reap nip prune shed
sprout weed dig branch exert grow clear claim exceed stop award grant bend commit launder lay
pervert wage boost achieve alleviate allocate cancel ease emerge eradicate follow impose improve
incur lower pursue recover repay roll stick tighten live cook spice stew overdo outstay rub hang
knock stand draw catch breathe lead raise cast launch light pay extol fish heap lick praise shower
sing suck bet hedge promise swear exchange agree find meet reflect account touch copy cut jot write
tot round revise deviate err slog flog throw brush call dwell press rush settle stay urge check
click visit shoot crawl damn chuck cloud provide hold shut scatter pass lock bury carry drop know
learn access mind report offer fill fold cross clench drum tap shrug bite bulk swallow trade shop
part invest hammer look outline recruit shortlist speak see work trace thrive descend derive
attribute convert adhere infatuate besot hook inure suffer recover twist fight sail skate score
move pose burn switch envisage foresee consume squeeze spread hem pack wind butter slag chat mean
flatter append""".split())
UK_US = [  # (UK fragment, US fragment) applied inside a token
    ("isation", "ization"), ("ise", "ize"), ("ised", "ized"), ("ising", "izing"), ("ises", "izes"),
    ("yse", "yze"), ("colour", "color"), ("labour", "labor"), ("armour", "armor"),
    ("savour", "savor"), ("honour", "honor"), ("favour", "favor"), ("behaviour", "behavior"),
    ("neighbour", "neighbor"), ("rumour", "rumor"), ("humour", "humor"), ("flavour", "flavor"),
    ("vigour", "vigor"), ("valour", "valor"), ("odour", "odor"), ("harbour", "harbor"),
    ("anaesth", "anesth"), ("paediat", "pediat"), ("gynaecolog", "gynecolog"),
    ("caesarean", "cesarean"), ("foetus", "fetus"), ("archaeolog", "archeolog"),
    ("mould", "mold"), ("tyre", "tire"), ("fibre", "fiber"), ("centre", "center"),
    ("sceptic", "skeptic"), ("labelling", "labeling"), ("skilful", "skillful"),
    ("programme", "program"), ("catalogue", "catalog"), ("travell", "travel"),
    ("woollen", "woolen"), ("judgement", "judgment"), ("licence", "license"),
    ("defence", "defense"), ("offence", "offense"), ("grey", "gray"), ("cheque", "check"),
    ("enrol", "enroll"), ("aeroplane", "airplane"), ("practise", "practice"),
]
UK_ONLY_SAFE = {"ise", "ised", "ising", "ises", "isation", "yse"}  # suffix rules only at word end
NEVER_IZE = {"rise", "wise", "otherwise", "precise", "concise", "promise", "premise", "advise",
             "devise", "revise", "supervise", "televise", "surprise", "expertise", "exercise",
             "franchise", "merchandise", "compromise", "comprise", "despise", "disguise", "enterprise",
             "improvise", "noise", "poise", "praise", "raise", "chemise", "cruise", "bruise",
             "arise", "demise", "excise", "incise", "apprise", "chastise", "circumcise", "paradise",
             "treatise", "anise", "guise", "mise", "sunrise", "moonrise", "upraise", "reprise",
             "revised", "revising", "revises", "supervised", "advised", "promised", "raised",
             "praised", "surprised", "exercised", "compromised", "comprised", "despised"}
NO_CHECK = {"cheque"}  # check is too ambiguous: keep cheque only


def normalize(s):
    s = s.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    s = s.replace("™", "").replace("…", "").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", s).strip()


@lru_cache(maxsize=None)
def spellings(tok):
    """British and American spellings of one token (lower case)."""
    out = {tok}
    if tok in NEVER_IZE:
        return out
    for uk, us in UK_US:
        if uk in NO_CHECK:
            continue
        if uk in UK_ONLY_SAFE:
            for t in list(out):
                if t.endswith(uk) and t not in NEVER_IZE and len(t) > len(uk) + 3:
                    out.add(t[: -len(uk)] + us)
            continue
        for t in list(out):
            if uk in t:
                out.add(t.replace(uk, us))
    return out


def _regular_verb(lemma):
    if lemma.endswith("e"):
        return {lemma + "s", lemma + "d", lemma[:-1] + "ing"}
    if re.search(r"[^aeiou]y$", lemma):
        return {lemma[:-1] + "ies", lemma[:-1] + "ied", lemma + "ing"}
    if re.search(r"(s|x|z|ch|sh)$", lemma):
        return {lemma + "es", lemma + "ed", lemma + "ing"}
    return {lemma + "s", lemma + "ed", lemma + "ing"}


@lru_cache(maxsize=None)
def verb_forms(tok):
    if getAllLemmas is None:
        return {tok} | _regular_verb(tok)
    lemmas = getAllLemmas(tok).get("VERB") or getAllLemmas(tok).get("AUX")
    if not lemmas:
        return set()
    out = {tok}
    for lem in lemmas:
        out.add(lem)
        for tag, forms in getAllInflections(lem, upos="VERB").items():
            out.update(forms)
    return out


@lru_cache(maxsize=None)
def noun_forms(tok):
    if getAllLemmas is None:
        return {tok, tok + "s"}
    lemmas = getAllLemmas(tok).get("NOUN")
    if not lemmas:
        return set()
    out = {tok}
    for lem in lemmas:
        if lem != tok:
            continue  # keep the listed number (e.g. "ashes", "manners" stay as listed)
        out.update(getAllInflections(lem, upos="NOUN").get("NNS", ()))
    return out


def tok_regex(forms, case_sensitive=False):
    alts = []
    for f in sorted(forms, key=len, reverse=True):
        r = re.escape(f).replace(r"\'", "'")
        r = r.replace("'", "['’]")
        r = r.replace(r"\-", r"[-\s]?")
        alts.append(r)
    body = "(?:" + "|".join(alts) + ")"
    return "(?-i:" + body + ")" if case_sensitive else body


# ---------------------------------------------------------------- parsing
POS_MARK = re.compile(r"\((?:n|v|adj|adv)\.(?:\s+and\s+(?:n|v|adj|adv)\.)?\)")


def split_parts(s):
    """'make (a cheque) out to' -> ['make', ('a cheque',), 'out', 'to']"""
    parts, i = [], 0
    for m in re.finditer(r"\(([^)]*)\)|\S+", s):
        if m.group(1) is not None:
            parts.append((m.group(1).strip(),))
        else:
            parts.append(m.group(0))
    # 'wood(s)' style -> a single token kept as-is (handled in token forms)
    merged = []
    for p in parts:
        if isinstance(p, str) and "(" in p and p.endswith(")") and not p.startswith("("):
            merged.append(p)  # e.g. wood(s
        else:
            merged.append(p)
    return merged


def expand_slash(tok):
    if "/" not in tok or tok in ("/",):
        return [tok]
    alts = tok.split("/")
    out = [alts[0]]
    for a in alts[1:]:
        if a.startswith("-") and "-" in alts[0]:
            out.append(alts[0].rsplit("-", 1)[0] + a)
        else:
            out.append(a)
    return [a for a in out if a]


def parse_line(raw):
    label = normalize(raw)
    s = label
    if re.fullmatch(r"-?[A-Za-z]+-?(-[A-Za-z]+-)?", s) and (s.startswith("-") or s.endswith("-")):
        return {"label": label, "key": s.lower(), "kind": "affix"}
    s = POS_MARK.sub("", s).strip()
    s = re.sub(r"[!?.]+$", "", s) if not re.search(r"\b(?:e\.g|i\.e|et al|cf|fig|ed|eds|p|pp)\.?$", s) else s
    s = s.strip(" .")
    s = re.sub(r"\s+", " ", s)
    if s.lower().startswith("to be "):
        s = s[3:]
    parts = split_parts(s)
    # leading "be" is optional when enough remains ("be fed up with" -> "fed up with")
    if parts and isinstance(parts[0], str) and parts[0].lower() == "be" and len(parts) >= 2:
        rest = [p for p in parts[1:]]
        if len(rest) >= 2 or (isinstance(rest[0], str) and len(rest[0]) >= 6):
            parts = rest
    key = " ".join(p if isinstance(p, str) else "(" + p[0] + ")" for p in parts).lower()
    return {"label": label, "key": key, "kind": "term", "parts": parts}


def _token_forms(tok, position, n_tokens, first_is_verb):
    low = tok.lower()
    case_sensitive = bool(re.fullmatch(r"[A-Z0-9]{2,6}s?", tok)) and low not in ("ok",)
    if low in POSS_WORDS:
        return ("re", POSS)
    if low in REFL_WORDS:
        return ("re", REFL)
    if low in PLACEHOLDERS:
        return ("re", GEN if low.endswith("'s") or low.endswith("’s") else WILD)
    if low in ARTICLES and position == 1 and first_is_verb:
        return ("det", low)  # meet a (tight) deadline / meet deadlines
    if low in ("can't", "cannot"):
        return ("forms", {"can't", "cannot", "can not", "couldn't", "could not"}, False)
    m = re.fullmatch(r"([\w'-]+)\((\w+)\)", tok)  # wood(s)
    if m:
        base = m.group(1).lower()
        return ("forms", {base, base + m.group(2).lower()}, False)
    forms = set()
    for alt in expand_slash(low):
        forms.add(alt)
        if n_tokens == 1:
            if not case_sensitive and re.fullmatch(r"[a-z][a-z'-]*", alt):
                forms |= noun_forms(alt)
                # listed -ing/-ed words are adjectives (challenging, rewarding, alarmed):
                # do not turn them back into other verb forms
                if not re.search(r"(ing|ed)$", alt):
                    forms |= verb_forms(alt)
        else:
            if position == 0 and first_is_verb:
                forms |= verb_forms(alt)
            if position == n_tokens - 1 and re.fullmatch(r"[a-z]{3,}", alt) and low not in PARTICLES:
                forms |= noun_forms(alt)
    if case_sensitive:
        forms = {f.upper() if f.lower() == f else f for f in expand_slash(tok)}
        forms |= {f + "s" for f in forms}
    else:
        forms = {sp for f in forms for sp in spellings(f)}
    return ("forms", forms, case_sensitive)


def build(term):
    """Adds 'pattern', 'queries' and 'anchors' to a parsed term."""
    parts = term["parts"]
    # decide optional/required parenthetical groups
    toks = [p for p in parts if isinstance(p, str)]
    seq = []  # items: ('tok', text) | ('opt', words) | ('wild',)
    for i, p in enumerate(parts):
        if isinstance(p, str):
            seq.append(("tok", p))
            continue
        inner = p[0]
        inner_low = inner.lower()
        if i == 0:  # leading group: optional unless the rest is a short/ambiguous single word
            rest = [x for x in parts[1:] if isinstance(x, str)]
            if len(rest) == 1 and len(rest[0]) <= 4:
                seq.extend(("tok", w) for w in inner.split())
            else:
                seq.append(("lead_opt", inner))
        elif i == len(parts) - 1:  # trailing group
            core = toks[0].lower() if len(toks) == 1 else ""
            if inner_low in OPTIONAL_TRAILING:
                continue
            # "inherent (in)" -> "inherent" is enough; "report (to)", "prone (to)" need the particle
            if inner_low in PARTICLES and (len(toks) >= 2 or (len(core) >= 7 and core != "attribute")):
                continue
            seq.extend(("tok", w) for w in inner.split())
        else:  # middle group: 0-3 free words
            if any(w.lower().split("/")[0] in PLACEHOLDERS or "/" in w for w in inner.split()):
                seq.append(("wild",))
            else:
                seq.append(("opt", inner))
    tok_items = [x for x in seq if x[0] == "tok"]
    n = len(tok_items)
    first = tok_items[0][1].lower() if tok_items else ""
    second = tok_items[1][1].lower() if n >= 2 else ""
    f0 = first.split("/")[0]
    verbish_next = (second in ARTICLES or second in POSS_WORDS or second in REFL_WORDS
                    or second in PLACEHOLDERS or second in PARTICLES
                    or second in {"it", "off", "down", "back", "over", "into", "through", "around",
                                  "about", "behind", "under", "eye", "head", "new", "great", "high"})
    first_is_verb = bool(n >= 2 and f0 not in FUNCTION and verb_forms(f0)
                         and (f0 in PHRASE_VERBS or verbish_next))
    regex_parts, ti = [], 0
    literal_runs, run = [], []  # for search queries
    anchor_forms, anchor_len = set(), -1
    for item in seq:
        if item[0] == "tok":
            kind, *rest = _token_forms(item[1], ti, n, first_is_verb)
            ti += 1
            if kind == "det":
                regex_parts.append(("det", r"(?:" + DET + r"\s+(?:[\w-]+\s+)?)?"))
                run.append([rest[0]] + (["the"] if rest[0] in ("a", "an") else []))
                continue
            if kind == "re":
                regex_parts.append(("sep", rest[0]))
                run.append(FILLERS[rest[0]])
                continue
            forms, cs = rest
            regex_parts.append(("sep", tok_regex(forms, cs)))
            base = item[1] if cs else item[1].lower()
            run.append(expand_slash(base) if "/" in base else [base])
            lit = re.sub(r"[^a-z]", "", item[1].lower())
            if len(lit) > anchor_len and item[1].lower() not in ARTICLES:
                anchor_len = len(lit)
                anchor_forms = {f.lower().split("-")[0].replace("’", "'") for f in forms}
        elif item[0] == "opt":
            regex_parts.append(("nosep", OPT_WORDS))
            run.append([item[1].lower()])
        elif item[0] == "wild":
            regex_parts.append(("sep", WILD))
            run.append(FILLERS[WILD])
        elif item[0] == "lead_opt":
            words = r"\s+".join(tok_regex({w.lower()}) for w in item[1].split())
            regex_parts.append(("lead", r"(?:" + words + r"\s+)?"))
    if run:
        literal_runs.append(run)
    body, need_sep = "", False
    for kind, r in regex_parts:
        if kind == "nosep" and not need_sep:  # right after an article slot
            body += r"(?:" + WORD + r"\s+){0,3}"
            continue
        if kind in ("lead", "nosep"):
            body += r
            need_sep = kind == "nosep"
        elif kind == "det":
            body += r"\s+" + r
            need_sep = False
        else:
            if need_sep:
                body += r"\s+"
            body += r
            need_sep = True
    pattern = r"(?<![\w-])" + body + r"(?![\w]|-\w)"
    term["pattern"] = pattern
    term["anchors"] = sorted(a for a in anchor_forms if a) or [first]
    term["queries"] = make_queries(literal_runs, first_is_verb, seq)
    term["case"] = any(_token_forms(t[1], 0, 2, False)[0] == "forms" and _token_forms(t[1], 0, 2, False)[2]
                       for t in tok_items)
    del term["parts"]
    return term


FILLERS = {POSS: ["their", "his", "her", "your"], REFL: ["themselves", "yourself"],
           WILD: ["me", "you", "them", "it"], GEN: ["his", "her", "their"]}


def make_queries(runs, first_is_verb, seq):
    """Alternatives (OR) of segment lists (AND) of literal phrases, e.g.
    [["take the initiative"], ["took the initiative"]]."""
    if not runs:
        return []
    segs = []
    for run in runs:
        phrase_alts = [""]
        for alts in run:
            phrase_alts = [(p + " " + a).strip() for p in phrase_alts for a in alts]
        segs.append(phrase_alts)
    base = [s[0] for s in segs]
    out = [base]
    if first_is_verb and base and getAllLemmas is not None:
        head = base[0].split(" ", 1)
        lem = (getAllLemmas(head[0]).get("VERB") or [head[0]])[0]
        infl = getAllInflections(lem, upos="VERB")
        for tag in ("VBD", "VBG", "VBZ"):
            for f in infl.get(tag, ())[:1]:
                if f != head[0]:
                    q = list(base)
                    q[0] = " ".join([f] + head[1:])
                    out.append(q)
    for s_i, s in enumerate(segs):  # slash alternatives and slot fillers
        for alt in s[1:4]:
            q = list(base)
            q[s_i] = alt
            out.append(q)
    # keep segments that carry content (drop lone particles like "up")
    cleaned = []
    for q in out:
        q2 = [s for s in q if not (s.lower() in PARTICLES or s.lower() in ARTICLES)]
        if q2 and q2 not in cleaned:
            cleaned.append(q2)
    return cleaned[:6]


def load_lessons(path):
    lessons, cur = {}, None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        m = re.fullmatch(r"\s*Lesson\s+(\d+)\s*", line)
        if m:
            cur = int(m.group(1))
            lessons[cur] = []
            continue
        if line.strip() and cur is not None:
            lessons[cur].append(line.strip())
    return lessons


def build_vocab(path):
    lessons = load_lessons(path)
    terms, by_key = [], {}
    lesson_ids = {}
    for L, words in lessons.items():
        ids = []
        for w in words:
            t = parse_line(w)
            k = t["key"]
            if k not in by_key:
                if t["kind"] == "term":
                    t = build(t)
                t["id"] = len(terms)
                t["lessons"] = []
                by_key[k] = t
                terms.append(t)
            t = by_key[k]
            if L not in t["lessons"]:
                t["lessons"].append(L)
            if t["id"] not in ids:
                ids.append(t["id"])
        lesson_ids[L] = ids
    return {"terms": terms, "lessons": lesson_ids}


class Matcher:
    """Finds all vocabulary terms in a text, with character spans."""

    def __init__(self, vocab):
        self.terms = [t for t in vocab["terms"] if t["kind"] == "term"]
        self.compiled = [(t["id"], re.compile(t["pattern"], re.I), t["anchors"]) for t in self.terms]

    def find(self, text, only=None):
        low = text.lower().replace("’", "'")
        spans = []
        for tid, rx, anchors in self.compiled:
            if only is not None and tid not in only:
                continue
            if not any(a in low for a in anchors):
                continue
            for m in rx.finditer(text):
                if m.end() > m.start():
                    spans.append((m.start(), m.end(), tid))
        spans.sort()
        return spans


if __name__ == "__main__":
    import sys
    v = build_vocab(sys.argv[1])
    json.dump(v, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(len(v["terms"]), "terms,", len(v["lessons"]), "lessons")
