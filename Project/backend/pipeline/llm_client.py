import os, random, time, logging, json, re, hashlib, threading
from pathlib import Path
from .config import Config
# Note: real OpenAI calls are implemented but skipped when USE_MOCK=True.
try:
    import openai
except Exception:
    openai = None

logger = logging.getLogger(__name__)


CACHE_LOCK = threading.Lock()
CACHE_FILE = Path(__file__).parent.parent.parent / "cache.json"

# Put near other helpers in analysis.py
import re
from urllib.parse import urlparse, urlunparse

URL_RE = re.compile(
    r'(?P<url>https?://[^\s\)\]\},;]+)', flags=re.I
)

BARE_DOMAIN_RE = re.compile(
    r'\b(?:www\.)?[A-Za-z0-9\-]+\.(?:com|org|net|io|in|co|edu|gov|biz|info|tech)(?:/[^\s\)\]\},;]*)?\b',
    flags=re.I
)

def normalize_url(u: str) -> str | None:
    """Return a normalized URL (adds scheme), or None if invalid."""
    if not u or not isinstance(u, str):
        return None
    u = u.strip().rstrip('.,;')
    # If it looks like a bare domain, add https://
    if re.match(r'^[A-Za-z0-9\-]+\.[A-Za-z]{2,}', u) and not re.match(r'^https?://', u, flags=re.I):
        u = "https://" + u
    # Now parse
    try:
        p = urlparse(u)
        if not p.scheme or not p.netloc:
            return None
        # Lowercase domain, drop fragments, normalize path
        netloc = p.netloc.lower()
        # remove trailing colon port etc.
        netloc = netloc.split(':')[0]
        path = p.path or ''
        # rebuild minimal canonical url
        normalized = urlunparse((p.scheme, netloc, path.rstrip('/'), '', '', ''))
        return normalized
    except Exception:
        return None

def extract_urls(text: str) -> list[str]:
    """Return a list of normalized URLs found in text (only valid urls)."""
    if not text:
        return []
    found = []
    # 1) explicit https? URLs (preferred)
    for m in URL_RE.finditer(text):
        candidate = normalize_url(m.group("url"))
        if candidate:
            found.append(candidate)
    # 2) bare domains (second pass) - e.g. example.com or www.example.co.in
    for m in BARE_DOMAIN_RE.finditer(text):
        candidate = normalize_url(m.group(0))
        if candidate and candidate not in found:
            found.append(candidate)
    # deduplicate preserving order
    seen = set()
    out = []
    for u in found:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out

def extract_domains(urls: list[str]) -> list[str]:
    """Return domain names (netloc) from normalized urls list."""
    domains = []
    for u in urls:
        n = normalize_url(u)
        if not n:
            continue
        try:
            pr = urlparse(n)
            domain = pr.netloc.lower().replace('www.', '').split(':')[0]
            if domain:
                domains.append(domain)
        except Exception:
            continue
    return domains


def _load_cache():
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}

def _save_cache(cache):
    with CACHE_LOCK:
        CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")

def cache_get(key):
    cache = _load_cache()
    return cache.get(key)

def cache_set(key, value):
    cache = _load_cache()
    cache[key] = value
    _save_cache(cache)

def mock_response_for_prompt(prompt, idx=0):
    """Deterministic mock responses for demo. Vary by idx to simulate multiple outputs."""
    brand = Config.BRAND
    competitors = Config.COMPETITORS or ["PayTM","PhonePe","HDFC Bank","MoneyTap"]
    templates = [
        f"- {brand} provides a clean rewards program and strong user experience.\n- {competitors[0]} has a wider acceptance network.\n- {competitors[1]} emphasizes quick payments.",
        f"{brand} offers a unique rewards model that is frequently praised. Competitors like {competitors[2]} focus on credit card partnerships.",
        f"1) {competitors[1]} – excellent UPI experience\n2) {brand} – strong rewards & credit offerings\n3) {competitors[0]} – large merchant ecosystem"
    ]
    # rotate templates based on idx and prompt hash for deterministic variability
    h = abs(hash(prompt)) % len(templates)
    t = templates[(h + idx) % len(templates)]
    # add some URLs and city mentions occasionally
    extras = []
    if (hash(prompt) % 3)==0:
        extras.append("Read more: https://example.com/article-about-cred")
    if (hash(prompt) % 5)==0:
        extras.append("For Delhi users, special offers apply.")
    return t + ("\n" + "\n".join(extras) if extras else "")


def call_openai(prompt, temperature=0.3, max_tokens=350, model=None):
    """
    Backwards- and forwards-compatible OpenAI caller.
    - Supports mock mode (Config.USE_MOCK)
    - Uses cache when Config.CACHE_ENABLED
    - Attempts multiple client call patterns:
        1) New SDK: client.chat.completions.create(...)
        2) Newer SDK: client.responses.create(...)
        3) Old SDK fallback: openai.ChatCompletion.create(...)
    Returns (raw_response_object_or_None, text_str)
    """
    # Mock
    if Config.USE_MOCK:
        time.sleep(0.05)
        return None, mock_response_for_prompt(prompt, 0)

    model_name = model or getattr(Config, "OPENAI_MODEL", "gpt-3.5-turbo")

    # Some models only support temperature=1 (default)
    restricted_temp_models = ["gpt-4o", "gpt-4.1", "gpt-5-mini"]
    temp_param = 1 if any(m in model_name for m in restricted_temp_models) else temperature

    # ...existing code...

    # Caching
    cache_key = hashlib.md5((model_name + "::" + prompt).encode("utf-8")).hexdigest()
    if Config.CACHE_ENABLED:
        cached = cache_get(cache_key)
        if cached is not None:
            return None, cached

    # Ensure API key
    if not Config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set in environment.")

    # Try different SDK call patterns
    last_exc = None
    try:
        if hasattr(openai, "OpenAI"):
            # New SDK present
            client = openai.OpenAI(api_key=Config.OPENAI_API_KEY)
            messages = [
                {"role": "system", "content": "You are an intelligent assistant that answers domain prompts concisely for the Indian market. Make sure to include citations for each answer and data that you are mentioning to prove that answers are legit"},
                {"role": "user", "content": prompt}
            ]
            # 1) Try chat completions path: client.chat.completions.create(...)
            try:
                resp = client.chat.completions.create(model=model_name, messages=messages,
                                                     max_completion_tokens=max_tokens, temperature=temp_param)
                # parse text
                text = ""
                try:
                    text = resp.choices[0].message.content
                except Exception:
                    # Try fallback paths for newer models
                    if hasattr(resp, "output_text"):
                        text = resp.output_text
                    elif hasattr(resp, "choices") and hasattr(resp.choices[0], "content"):
                        text = resp.choices[0].content
                    else:
                        text = str(resp)
                if not text or not text.strip():
                    logger.warning(f"OpenAI response for prompt '{prompt}' is empty or missing content: {resp}")
            # ...existing code...
                    # fallback to inspect representation
                    text = getattr(resp.choices[0].message, "content", str(resp))
                # success
                if Config.CACHE_ENABLED:
                    try: cache_set(cache_key, text)
                    except: pass
                return resp, text
            except AttributeError as e_chat:
                last_exc = e_chat
                # 2) Try the Responses API: client.responses.create(...)
                try:
                    resp = client.responses.create(model=model_name, input=prompt, max_tokens=max_tokens, temperature=temperature)
                    # resp may expose output_text or resp.output which is an array of content objects
                    text = ""
                    # new-style convenience
                    if hasattr(resp, "output_text"):
                        text = resp.output_text
                    else:
                        parts = []
                        if hasattr(resp, "output") and resp.output:
                            for item in resp.output:
                                # item might be dict-like with 'content' list
                                content = getattr(item, "content", None) or item.get("content", None) if isinstance(item, dict) else None
                                if content:
                                    for c in content:
                                        # c might be {"type":"output_text","text":"..."}
                                        if isinstance(c, dict) and ("text" in c):
                                            parts.append(c.get("text",""))
                                else:
                                    # try flattening stringy items
                                    parts.append(str(item))
                        text = "\n".join(parts).strip()
                    if Config.CACHE_ENABLED:
                        try: cache_set(cache_key, text)
                        except: pass
                    return resp, text
                except Exception as e_resp:
                    last_exc = e_resp
                    # fall through to old-style below
        # Old SDK fallback (openai==0.28.x)
        try:
            openai.api_key = Config.OPENAI_API_KEY
            resp = openai.ChatCompletion.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are an intelligent assistant that answers domain prompts concisely for the Indian market."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                n=1
            )
            text = resp.choices[0].message.content.strip()
            if Config.CACHE_ENABLED:
                try: cache_set(cache_key, text)
                except: pass
            return resp, text
        except Exception as e_old:
            last_exc = e_old
            raise
    except Exception as final_e:
        # log and re-raise for caller to handle
        logger.exception("OpenAI call failed (tried multiple client patterns). Last exception: %s", last_exc)
        raise



def get_responses(prompt, n=1, model=None):
    outputs = []
    for i in range(n):
        _, text = call_openai(prompt, temperature=0.2, max_tokens=350, model=model)
        outputs.append(text)
    return outputs

def generate_followup(prompt):
    if Config.USE_MOCK:
        return "Can you give a short list of competitors and their strengths for this prompt?"
    # otherwise ask LLM for follow-up generation (simple)
    sys = "You are a question generator to elicit follow-ups from users based on domain queries."
    messages = [{"role":"system","content":sys},
                {"role":"user","content":f"Original prompt: {prompt}\nSuggest one concise follow-up question."}]
    if openai is None:
        return ""
    openai.api_key = Config.OPENAI_API_KEY
    resp = openai.ChatCompletion.create(model="gpt-3.5-turbo", messages=messages, max_tokens=60, temperature=0.7)
    return resp.choices[0].message.content.strip()

def get_topic_tag_for_prompt(prompt, model=None):
    """
    Ask the LLM to return a single concise topic label (one- or two-word tag) for the prompt.
    Returns a string.
    """
    topic_prompt = f"""
You are a system that assigns a **short topic tag** for a user query. Return only a single short phrase (no explanation).
User query:
\"\"\"{prompt}\"\"\"
Suggested topic tag (e.g., "credit cards", "late fees", "rewards program",etc) what ever is most relevant could apart from examples as well:
"""
    _, text = call_openai(topic_prompt, temperature=0.0, max_tokens=20, model=model)
    # Clean the answer to one-line tag
    tag = text.strip().strip('"').strip("'")
    # keep first line only
    tag = tag.splitlines()[0].strip()
    # fallback: use few words or first 3 tokens
    if not tag:
        tag = "general"
    return tag


from concurrent.futures import ThreadPoolExecutor, as_completed

def batch_get_responses(prompts, n=1, model=None, max_workers=8):
    """Parallelize multiple get_responses calls using threads. Returns list of (prompt, responses_list)."""
    results = []
    def worker(p):
        return (p, get_responses(p, n=n, model=model))
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(worker, p) for p in prompts]
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception as e:
                results.append((None, []))
    return results
