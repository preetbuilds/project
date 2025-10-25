# backend/pipeline/web_trends.py
import json, time, logging, os
from pathlib import Path
from pytrends.request import TrendReq
import requests
from dateutil import parser as dateparser
from collections import Counter, defaultdict

logger = logging.getLogger("web_trends")

CACHE_DIR = Path(__file__).resolve().parents[1] / "outputs"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def _write_cache(name, data):
    p = CACHE_DIR / name
    p.write_text(json.dumps(data, indent=2), encoding='utf-8')

def _read_cache(name):
    p = CACHE_DIR / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return None

def get_pytrends_candidates(keywords, country='IN', backoff=1, tz=0, use_cache=True):
    """
    keywords: list of seed queries (brand, competitors, generic terms)
    returns dict: { 'related_rising': Counter(...), 'related_top': Counter(...) }
    Caches to outputs/pytrends_cache.json
    """
    cache = _read_cache("pytrends_cache.json") if use_cache else None
    if cache:
        logger.info("Loaded pytrends cache")
        return cache

    pytrends = TrendReq(hl=f'{country.lower()}', tz=tz)
    related_rising = Counter()
    related_top = Counter()

    for kw in keywords:
        try:
            pytrends.build_payload([kw], cat=0, timeframe='today 12-m', geo=country, gprop='')
            time.sleep(backoff)
            related = pytrends.related_queries()
            r = related.get(kw, {})
            if r:
                rising = r.get('rising') or []
                top = r.get('top') or []
                # 'rising' and 'top' are DataFrames or lists - normalize
                for entry in rising if hasattr(rising, '__iter__') else []:
                    # if it's a dict-like row (pytrends returns DataFrame), try to read query/value
                    try:
                        q = entry['query'] if isinstance(entry, dict) else str(entry)
                    except Exception:
                        # fallback: convert to str
                        q = str(entry)
                    if q:
                        related_rising[q.lower()] += 1
                for entry in top if hasattr(top, '__iter__') else []:
                    try:
                        q = entry['query'] if isinstance(entry, dict) else str(entry)
                    except Exception:
                        q = str(entry)
                    if q:
                        related_top[q.lower()] += 1
        except Exception as e:
            logger.exception("pytrends fetch failed for %s: %s", kw, e)
            # continue with others

    result = {
        "related_rising": dict(related_rising.most_common(200)),
        "related_top": dict(related_top.most_common(200)),
        "fetched_at": time.time()
    }
    _write_cache("pytrends_cache.json", result)
    return result


def get_news_candidates(qs, api_key=None, page_size=50, from_days=7, use_cache=True):
    """
    qs: list of short queries (brand and variations), aggregated with OR
    returns dict: { 'articles': [...], 'title_counter': Counter(), 'source_counter': Counter() }
    Caches to outputs/news_cache.json
    """
    if use_cache:
        cache = _read_cache("news_cache.json")
        if cache:
            logger.info("Loaded news cache")
            return cache

    if not api_key:
        logger.warning("No NEWSAPI_KEY provided; news candidate extraction skipped.")
        return {"articles": [], "title_counter": {}, "source_counter": {}, "fetched_at": time.time()}

    # Build query string; we'll fetch for each term to be polite rather than one big OR (helps relevance)
    articles = []
    titles = Counter()
    sources = Counter()
    headers = {"User-Agent": "ProAnalyzeBot/1.0"}
    base = "https://newsapi.org/v2/everything"

    for q in qs:
        params = {
            "q": q,
            "pageSize": page_size,
            "sortBy": "relevancy",
            "language": "en",
            "apiKey": api_key,
        }
        try:
            r = requests.get(base, params=params, headers=headers, timeout=10)
            r.raise_for_status()
            payload = r.json()
            for art in payload.get("articles", []):
                # normalize article fields
                a = {
                    "source": art.get("source", {}).get("name") or "",
                    "title": art.get("title") or "",
                    "description": art.get("description") or "",
                    "url": art.get("url") or "",
                    "publishedAt": art.get("publishedAt") or ""
                }
                articles.append(a)
                if a["title"]:
                    titles[a["title"].strip().lower()] += 1
                if a["source"]:
                    sources[a["source"].strip().lower()] += 1
        except Exception as e:
            logger.exception("newsapi fetch failed for %s: %s", q, e)
            continue
        time.sleep(1)  # polite pause between queries

    result = {
        "articles": articles,
        "title_counter": dict(titles.most_common(500)),
        "source_counter": dict(sources.most_common(500)),
        "fetched_at": time.time()
    }
    _write_cache("news_cache.json", result)
    return result


def merge_and_score_candidates(pytrends_res, news_res, response_texts, top_k=40):
    """
    Combine pytrends rising/top and news article titles + LLM responses to produce
    a scored candidate list of topic phrases.
    - response_texts: list[str] (corpus of responses)
    Returns: list of dicts: {'candidate': phrase, 'score': float, 'sources': {...}}
    """
    cands = Counter()
    sources_map = defaultdict(lambda: {"pytrends": 0, "news": 0, "responses": 0})

    # pytrends
    for k, v in (pytrends_res.get("related_rising") or {}).items():
        cands[k] += float(v) * 2.0   # weight rising higher
        sources_map[k]["pytrends"] += v
    for k, v in (pytrends_res.get("related_top") or {}).items():
        cands[k] += float(v) * 1.0
        sources_map[k]["pytrends"] += v

    # news titles: crawl titles and extract noun-phrases (simple: use title strings)
    for title, cnt in (news_res.get("title_counter") or {}).items():
        # normalize: lower + trim
        key = title.strip().lower()
        cands[key] += float(cnt) * 1.5
        sources_map[key]["news"] += cnt

    # from response_texts: extract frequent multiword ngrams (2-4 words)
    from collections import Counter
    import re
    tokens = []
    for t in response_texts:
        # basic cleanup
        clean = re.sub(r'[\(\)\[\]\{\}"\']', ' ', t.lower())
        words = re.findall(r'\w+', clean)
        tokens.extend(words)

    # ngram extraction (2..4)
    ngram_counts = Counter()
    N = len(tokens)
    for n in (4, 3, 2):
        for i in range(0, max(0, N - n + 1)):
            ng = " ".join(tokens[i:i+n])
            if any(len(w) <= 1 for w in ng.split()):  # skip tiny words
                continue
            ngram_counts[ng] += 1
    # add to candidates with modest weight
    for k, v in ngram_counts.most_common(500):
        cands[k] += float(v) * 0.8
        sources_map[k]["responses"] += v

    # Produce merged list sorted by score
    merged = []
    for k, score in cands.most_common(top_k * 3):
        merged.append({
            "candidate": k,
            "score": float(score),
            "sources": sources_map[k]
        })

    # deduplicate near-duplicates via simple substring merging: if a shorter candidate is contained in longer with similar score,
    # prefer the longer phrase (heuristic). We'll implement a simple pass:
    final = []
    used = set()
    for entry in merged:
        if entry["candidate"] in used:
            continue
        # check if any already taken candidate is substring
        skip = False
        for f in final:
            if entry["candidate"] in f["candidate"] or f["candidate"] in entry["candidate"]:
                # keep the longer phrase with higher score
                if len(entry["candidate"]) > len(f["candidate"]) and entry["score"] >= f["score"]:
                    # replace f with entry
                    final.remove(f)
                    final.append(entry)
                    used.add(entry["candidate"])
                    skip = True
                    break
                else:
                    skip = True
                    break
        if not skip:
            final.append(entry)
            used.add(entry["candidate"])
        if len(final) >= top_k:
            break

    return final
