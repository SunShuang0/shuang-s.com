"""Cut the best excerpt out of an article.

Rule 1: an excerpt is 100-200 words of whole sentences, chosen to contain as many
        different words of the lesson as possible.
Rule 2: if the article holds only ONE word of the lesson, the excerpt is just the
        sentence with that word plus the sentence before and after it.
"""
import re

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
ABBREV = re.compile(r"(?:Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|vs|etc|No|Gen|Col|Lt|Sgt|Rev|Inc|Ltd|Co|"
                    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|approx|fig|cf|ed|eds|al|"
                    r"e\.g|i\.e|a\.m|p\.m|U\.S|U\.K|U\.N|[A-Z])\.")
MIN_WORDS, MAX_WORDS = 100, 200


def words(s):
    return len(WORD_RE.findall(s))


def sentences(text):
    """[(start, end)] character ranges of sentences; paragraph breaks always split."""
    out = []
    for para in re.finditer(r"[^\n]+", text):
        p0, ptxt = para.start(), para.group(0)
        start = 0
        for m in re.finditer(r"[.!?]+[\"'”’)\]]*(?=\s+[\"'“‘(\[]?[A-Z0-9])", ptxt):
            chunk = ptxt[start:m.end()].split()
            if chunk and ABBREV.fullmatch(chunk[-1].lstrip("(\"'“‘")):
                continue
            end = m.end()
            if ptxt[start:end].strip():
                out.append((p0 + start, p0 + end))
            start = end
            while start < len(ptxt) and ptxt[start].isspace():
                start += 1
        if ptxt[start:].strip():
            out.append((p0 + start, p0 + len(ptxt.rstrip())))
    return out


def best_window(text, spans, lesson_terms):
    """Returns (start, end) of the excerpt for one lesson, or None.

    spans: [(start, end, term_id)] for the whole article.
    lesson_terms: set of term ids of the lesson.
    """
    sents = sentences(text)
    if not sents:
        return None
    wc = [words(text[a:b]) for a, b in sents]
    hits = [set() for _ in sents]
    other = [0] * len(sents)
    si = 0
    for a, b, tid in spans:
        while si < len(sents) - 1 and a >= sents[si][1]:
            si += 1
        j = si
        while j > 0 and a < sents[j][0]:
            j -= 1
        if tid in lesson_terms:
            hits[j].add(tid)
        else:
            other[j] += 1
    all_hits = set().union(*hits)
    if not all_hits:
        return None
    if len(all_hits) >= 2:
        best, best_key = None, None
        for i in range(len(sents)):
            cov, n, oth = set(), 0, 0
            for j in range(i, len(sents)):
                n += wc[j]
                if n > MAX_WORDS:
                    break
                cov |= hits[j]
                oth += other[j]
                if n >= MIN_WORDS or (i == 0 and j == len(sents) - 1):
                    key = (len(cov), oth, -n)
                    if best_key is None or key > best_key:
                        best, best_key = (i, j), key
        if best and best_key[0] >= 2:
            return sents[best[0]][0], sents[best[1]][1]
    # only one lesson word (or words too far apart): sentence before + sentence + sentence after
    for k, h in enumerate(hits):
        if h:
            i, j = max(0, k - 1), min(len(sents) - 1, k + 1)
            while sum(wc[i:j + 1]) > MAX_WORDS and j > k:
                j -= 1
            while sum(wc[i:j + 1]) > MAX_WORDS and i < k:
                i += 1
            if sum(wc[i:j + 1]) > MAX_WORDS + 60:  # one giant sentence: skip
                return None
            return sents[i][0], sents[j][1]
    return None
