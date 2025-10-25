import re, logging, statistics, json
import requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed
from .config import Config
from .llm_client import call_openai
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

from urllib.parse import urlparse
from collections import Counter, defaultdict
from .config import Config
import pandas as pd
import math

logger = logging.getLogger(__name__)

def extract_urls(text):
    """Find explicit http(s) URLs and bare domain mentions (example.com)."""
    if not text:
        return []
    found = set()

    # 1) explicit http(s) URLs
    for m in re.findall(r"https?://[^\s\)\]\},;]+", text, flags=re.I):
        found.add(m.strip().rstrip('.,;'))

    # 2) bare domains like example.com/path or www.example.co.in or example.org
    # Basic domain pattern (only common TLDs kept small; expand as needed)
    domain_pattern = r'\b(?:https?://)?(?:www\.)?([a-z0-9\-]+\.(?:com|org|net|io|in|co|edu|gov|tech|biz|info)(?:/[^\s\)\]\},;]*)?)\b'
    for m in re.findall(domain_pattern, text, flags=re.I):
        candidate = m.strip().rstrip('.,;')
        # if extracted part already has http added above, skip duplication
        if not candidate.startswith("http"):
            # convert to explicit URL for later crawling convenience
            if not candidate.startswith("http"):
                if candidate.startswith("www."):
                    found.add("https://" + candidate)
                else:
                    found.add("https://" + candidate)
    return list(found)


def extract_domains(urls):
    """Return cleaned domain strings from a list of urls/domains (strip paths)."""
    domains = []
    for u in urls:
        try:
            # normalize: if it doesn't startwith http, add scheme for urlparse
            if not re.match(r'^https?:', u, flags=re.I):
                u = "https://" + u
            from urllib.parse import urlparse
            p = urlparse(u)
            domain = (p.netloc or p.path).lower().replace("www.", "")
            # strip possible trailing slashes
            domain = domain.split(':')[0]
            domain = domain.strip().rstrip('/')
            if domain:
                domains.append(domain)
        except Exception:
            continue
    return domains

def extract_table_items(text, brand, competitors=None):
    """
    Extracts items from a table-like response.
    Returns:
      - items: list of dicts {name, features, citations}
      - brand_position: index (1-based) of brand in items
      - competitors_mentioned: list of competitor names found
      - citations_by_brand: dict {brand_name: [citations]}
    """
    items = []
    competitors_mentioned = set()
    citations_by_brand = {}
    brand_position = None

    # Split into lines and detect items
    lines = text.splitlines()
    # Accept both table and markdown list formats
    item_re = re.compile(r'^\s*(?:\d+[\.\)]|\-|\*)\s*(\*\*[A-Za-z0-9\-\s]+\*\*|[A-Za-z0-9\-\s]+)\s*[-:]?\s*(.+)?')
    citation_re = re.compile(r'(?:\+|\(|:)\s*([A-Za-z0-9\.,\s\-_/]+)')


    for idx, ln in enumerate(lines):
        m = item_re.match(ln)
        if m:
            name = m.group(1).replace('**', '').replace('*', '').strip()
            features = m.group(2).strip() if m.group(2) else ""
            citations = []
            for cm in citation_re.finditer(features):
                citations += [c.strip() for c in cm.group(1).split(',') if c.strip()]
            items.append({'name': name, 'features': features, 'citations': citations})
            citations_by_brand[name] = citations
            if name.lower() == brand.lower():
                brand_position = len(items)
            if competitors:
                for comp in competitors:
                    if comp.lower() != brand.lower() and comp.lower() in name.lower():
                        competitors_mentioned.add(comp)
            else:
                if name.lower() != brand.lower():
                    competitors_mentioned.add(name)
    return items, brand_position, list(competitors_mentioned), citations_by_brand
def detect_list_type_and_items(text):
    """
    Robustly detect whether a response is:
     - ordered (1., 1)  or 1) or 1. at line start)
     - unordered (-, *) bullet list
     - paragraph (fallback)

    Returns ("ordered"/"unordered"/"paragraph", [items])
    """
    if not text or not text.strip():
        return "paragraph", []

    # Normalize newlines
    t = text.strip()

    # If it has many newline-separated parts, check for list-like starts
    lines = [ln.rstrip() for ln in re.split(r'\r?\n', t) if ln.strip()]
    ordered_items = []
    unordered_items = []

    # Quick pass: lines that start with a list token
    for ln in lines:
        m_ord = re.match(r'^\s*(\d+)[\.\)\:]\s+(.*)', ln)
        m_bul = re.match(r'^\s*[-\*\u2022]\s+(.*)', ln)  # supports bullet char
        if m_ord:
            ordered_items.append(m_ord.group(2).strip())
        elif m_bul:
            unordered_items.append(m_bul.group(1).strip())
        else:
            # also detect lines starting with numbering like "1)Text" (no space)
            m_ord2 = re.match(r'^\s*(\d+)[\.\)](.*)', ln)
            if m_ord2:
                ordered_items.append(m_ord2.group(2).strip())

    # If many ordered items detected, treat as ordered
    if len(ordered_items) >= 2:
        return "ordered", ordered_items
    if len(unordered_items) >= 2:
        return "unordered", unordered_items

    # fallback: try to split by numbering tokens inside the paragraph
    # e.g. "1) First. 2) Second. 3) Third."
    split_items = [s.strip() for s in re.split(r'(?:\s|^)(?=\d+[\.\)])\d+[\.\)]\s*', t) if s.strip()]
    # If split found multiple plausible items, return as ordered
    if len(split_items) >= 2:
        # sometimes the split leaves first element empty; filter empties
        return "ordered", split_items

    # fallback: treat whole text as a single paragraph item
    return "paragraph", [t]


def find_brand_position(items, brand):
    # items: list of strings (1-indexed)
    brand_lower = brand.lower()
    brand_re = re.compile(r'\b' + re.escape(brand_lower) + r'\b', flags=re.I)
    for i, it in enumerate(items, start=1):
        # Remove markdown formatting for robust matching
        cleaned = re.sub(r'[\*\_`]', '', it)
        if brand_re.search(cleaned.lower()):
            return i
    return None

def detect_city_mention(text):
    # simple heuristic: common city list... (small list)
    cities = ["Delhi","Mumbai","Bengaluru","Bangalore","Chennai","Kolkata","Hyderabad","Pune","Ahmedabad"]
    found = []
    for c in cities:
        if re.search(rf"\\b{re.escape(c)}\\b", text, flags=re.I):
            found.append(c)
    return found


def simple_sentiment_score(text):
    """Return polarity score between -1 (negative) and +1 (positive)"""
    model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1)
    # probs order: [negative, neutral, positive]
    polarity = (-1 * probs[0][0] + 0 * probs[0][1] + 1 * probs[0][2]).item()
    normalized = polarity
    label = "neutral"
    if normalized > 0:
        label = "positive"
    elif normalized < 0:
        label = "negative"
    return normalized, label



def analyze_responses(responses, brand, competitors=None):
    """
    responses: list of dicts with keys: prompt, response_text, run_id, response_id
    Returns: detailed rows and KPI summary
    """
    detailed = []
    total = len(responses)
    mentions = 0
    positions = []
    sent_pos = 0
    sent_neg = 0
    domains_counter = Counter()
    topic_counter = Counter()
    for r in responses:
        text = r["response_text"]
        urls = extract_urls(text)
        domains = extract_domains(urls)
        for d in domains:
            domains_counter[d]+=1
        list_type, items = detect_list_type_and_items(text)
        pos = None
        if list_type in ("ordered","unordered"):
            pos = find_brand_position(items, brand)
        else:
            # paragraph -> detect presence
            pos = 1 if brand.lower() in text.lower() else None
        if pos is not None:
            mentions += 1
            positions.append(pos)
        cities = detect_city_mention(text)
        sent_score, sent_label = simple_sentiment_score(text)
        if sent_label=="positive":
            sent_pos+=1
        if sent_label=="negative":
            sent_neg+=1
        # gather simple topics as top bigrams/terms (very naive)
        words = re.findall(r"\\w+", text.lower())
        for w in words:
            if len(w)>4 and w not in (brand.lower(),):
                topic_counter[w]+=1
        detailed.append({
            "run_id": r.get("run_id"),
            "prompt_text": r.get("prompt"),
            "response_id": r.get("response_id"),
            "response_text": text.replace('\\n',' \\n '),
            "list_type": list_type,
            "position": pos,
            "city_mentioned": ",".join(cities),
            "sentiment_score": round(sent_score,3),
            "sentiment_label": sent_label,
            "citations": urls
        })
    # KPIs
    mention_rate = mentions / total if total else 0.0
    avg_position = float(statistics.mean(positions)) if positions else None
    top3_count = sum(1 for p in positions if p is not None and p<=3)
    top3_share = top3_count / total if total else 0.0
    sent_pos_pct = sent_pos / total if total else 0.0
    sent_neg_pct = sent_neg / total if total else 0.0
    kpis = {
        "run_id": responses[0].get("run_id") if responses else "",
        "mention_rate": round(mention_rate,3),
        "avg_position": round(avg_position,3) if avg_position is not None else "",
        "top3_share": round(top3_share,3),
        "sent_pos_pct": round(sent_pos_pct,3),
        "sent_neg_pct": round(sent_neg_pct,3),
        "prompts_count": total
    }
    # convert detailed to dataframe
    df = pd.DataFrame(detailed)
    add_sentiment()
    return df, kpis, domains_counter, topic_counter


# ...existing code...

def analyze_with_llm(response_text, brand, competitors, model=None):
    """
    Send the raw response_text back to the LLM and ask for structured JSON.
    Returns a dict with keys: brand_mentioned, brand_position, sentiment, sentiment_score, citations, competitors_mentioned, city_mentions
    """
    prompt = (
        "You are an assistant that extracts structured metadata from an AI-generated response.\n"
        "Return a JSON object ONLY (no extra commentary). The JSON must have the following keys:\n"
        "- brand_mentioned: boolean\n"
        "- brand_position: integer (1-based if in a list, 0 if not present)\n"
        "- sentiment: one of \"positive\",\"neutral\",\"negative\"\n"
        "- sentiment_score: float between -1 and 1 (negative to positive)\n"
        "- citations: list of extracted URLs or domain strings found in the response\n"
        "- competitors_mentioned: list of competitor names mentioned\n"
        "- city_mentions: list of city names mentioned\n\n"
        "RESPONSE_TEXT:\n"
        f"{response_text}\n\n"
        "Please respond with strict JSON.\n"
    )
    try:
        _, text = call_openai(prompt, temperature=0.0, max_tokens=300, model=model)
        text = text.strip()
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end != -1:
            candidate = text[start:end+1]
            try:
                parsed = json.loads(candidate)
                score,sentiment = simple_sentiment_score(response_text)
                urls = extract_urls(response_text)
                list_type, items = detect_list_type_and_items(text)
                pos = None
                if list_type in ("ordered","unordered"):
                    pos = find_brand_position(items, brand)
                else:
                    pos = 1 if brand.lower() in text.lower() else None
                parsed["sentiment"] = sentiment
                parsed['sentiment_score'] = score
                parsed['citations'] = urls
                parsed['brand_position'] = pos
                return parsed
            except Exception:
                # last-resort heuristics
                return {
                    "brand_mentioned": (brand.lower() in response_text.lower()),
                    "brand_position": 1 if brand.lower() in response_text.lower() else 0,
                    "sentiment": "neutral",
                    "sentiment_score": 0.0,
                    "citations": [],
                    "competitors_mentioned": [],
                    "city_mentions": []
                }
        add_sentiment()
    except Exception as e:
        return {
            "brand_mentioned": (brand.lower() in response_text.lower()),
            "brand_position": 1 if brand.lower() in response_text.lower() else 0,
            "sentiment": "neutral",
            "sentiment_score": 0.0,
            "citations": [],
            "competitors_mentioned": [],
            "city_mentions": []
        }
# ...existing code...

def fetch_metadata(url, timeout=6):
    """Fetch page and extract title and meta description. Returns dict or None on failure."""
    try:
        headers = {"User-Agent":"ProAnalyzeBot/1.0 (+https://example.com)"}
        r = requests.get(url, timeout=timeout, headers=headers)
        if r.status_code != 200:
            return {"url": url, "title": "", "description": "", "status": r.status_code}
        soup = BeautifulSoup(r.text, "html.parser")
        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        desc_tag = soup.find("meta", attrs={"name":"description"}) or soup.find("meta", attrs={"property":"og:description"})
        description = (desc_tag["content"] if desc_tag and "content" in desc_tag.attrs else "") if desc_tag else ""
        return {"url": url, "title": title, "description": description, "status": 200}
    except Exception as e:
        return {"url": url, "title": "", "description": "", "status": "error"}

def add_sentiment(): 
    data = pd.read_csv("../backend/outputs/raw_responses.csv")
    csv_path = "../backend/outputs/detailed_analysis.csv"
    df = pd.read_csv(csv_path)
    sentiment_scores = []
    sentiment_labels = []

    for text in data["response_text"]:
        score, label = simple_sentiment_score(text)
        sentiment_scores.append(score)
        sentiment_labels.append(label)
    
    df["sentiment_score"] = sentiment_scores
    df["sentiment_label"] = sentiment_labels

    df.to_csv(csv_path, index=False)


add_sentiment()

