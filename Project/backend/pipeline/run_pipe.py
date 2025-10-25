# backend/pipeline/run_pipeline.py
import os
import json
import logging
import time
import re
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

# third-party
from tqdm import tqdm
import pandas as pd

# relative imports from package
from .config import Config
from .llm_client import get_responses, generate_followup, call_openai, batch_get_responses
from .analysis import analyze_responses, analyze_with_llm, extract_table_items, fetch_metadata, extract_domains

logger = logging.getLogger("run_pipeline")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))


def load_prompts(path):
    df = pd.read_csv(path)
    if 'prompt' in df.columns:
        return df['prompt'].dropna().astype(str).tolist()
    else:
        # fallback to first column
        return df.iloc[:, 0].dropna().astype(str).tolist()


def safe_get_topic_tag(prompt, model=None):
    """
    Try to use llm_client.get_topic_tag_for_prompt if available (LLM-based tag).
    Otherwise, fall back to a short heuristic tag (first 3 words).
    """
    try:
        # lazily import to avoid circular import issues
        from .llm_client import get_topic_tag_for_prompt
        return get_topic_tag_for_prompt(prompt, model=model or Config.OPENAI_MODEL)
    except Exception:
        # heuristic fallback: take first 3-4 meaningful words as tag
        words = re.findall(r'\w+', prompt.lower())
        if not words:
            return "general"
        tag = " ".join(words[:3])
        return tag


def run():
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    logger.info(f"Starting run {run_id} — domain prompts: (reading) ; question prompts: (reading)")

    # Ensure output dir exists
    outdir = Config.OUTPUT_DIR
    outdir.mkdir(parents=True, exist_ok=True)

    # Load prompts from CSVs
    domain_prompts = load_prompts(Config.DOMAIN_CSV)
    question_prompts = load_prompts(Config.QUESTIONS_CSV)
    logger.info(f"Starting run {run_id} — domain prompts: {len(domain_prompts)} ; question prompts: {len(question_prompts)}")

    # Build prompt -> topic map (LLM-assisted, cached)
    all_prompts = list(dict.fromkeys(domain_prompts + question_prompts))  # deduplicate, keep order
    prompt_topic_map = {}

    if all_prompts:
        logger.info("Tagging prompts with concise topic labels (this may call LLMs; cached when enabled).")
        # Use a ThreadPoolExecutor to speed up topic tagging but keep a modest concurrency to avoid rate limits
        max_workers = min(6, max(1, Config.BATCH_SIZE))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(safe_get_topic_tag, p, Config.OPENAI_MODEL): p for p in all_prompts}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Prompt topic tagging"):
                prompt = futures[fut]
                try:
                    tag = fut.result()
                except Exception:
                    tag = "general"
                prompt_topic_map[prompt] = tag

    # Collect responses (domain prompts + follow-ups + question prompts)
    all_responses = []
    # Process domain prompts
    logger.info("Fetching responses for domain prompts...")
    for idx, prompt in enumerate(tqdm(domain_prompts, desc="Domain prompts")):
        try:
            outs = get_responses(prompt, n=Config.NUM_RESPONSES, model=Config.OPENAI_MODEL)
        except Exception as e:
            logger.exception("Failed to get responses for prompt (domain): %s", prompt)
            outs = []
        for i, out in enumerate(outs):
            all_responses.append({
                "run_id": run_id,
                "prompt": prompt,
                "response_id": f"domain_{idx}_{i}",
                "response_text": out
            })

        # generate follow-ups if configured
        for f in range(Config.FOLLOW_UPS):
            try:
                follow_q = generate_followup(prompt)
            except Exception:
                follow_q = None
            if follow_q:
                try:
                    f_outs = get_responses(follow_q, n=1, model=Config.OPENAI_MODEL)
                except Exception:
                    f_outs = []
                for i, out in enumerate(f_outs):
                    all_responses.append({
                        "run_id": run_id,
                        "prompt": follow_q,
                        "response_id": f"domain_{idx}_follow_{f}_{i}",
                        "response_text": out
                    })

    # Process question prompts
    logger.info("Fetching responses for question prompts...")
    for qidx, prompt in enumerate(tqdm(question_prompts, desc="Question prompts")):
        try:
            outs = get_responses(prompt, n=Config.NUM_RESPONSES, model=Config.OPENAI_MODEL)
        except Exception as e:
            logger.exception("Failed to get responses for prompt (question): %s", prompt)
            outs = []
        for i, out in enumerate(outs):
            all_responses.append({
                "run_id": run_id,
                "prompt": prompt,
                "response_id": f"quest_{qidx}_{i}",
                "response_text": out
            })

    # Persist raw responses immediately
    rawf = outdir / "raw_responses.csv"
    pd.DataFrame(all_responses).to_csv(rawf, index=False)
    logger.info(f"Wrote raw responses to {rawf} ({len(all_responses)} rows)")

    # ANALYSIS PHASE
    logger.info("Starting analysis phase (mode=%s)", Config.ANALYSIS_MODE)
    # If heuristic mode, use analyze_responses to produce df_det and kpis
    if Config.ANALYSIS_MODE != "llm":
        df_det, kpis, domains_counter, topic_counter = analyze_responses(all_responses, Config.BRAND, Config.COMPETITORS)
        # attach prompt_topic for each response row
        if 'prompt_text' in df_det.columns:
            df_det['prompt_topic'] = df_det['prompt_text'].apply(lambda p: prompt_topic_map.get(p, "general"))
        else:
            df_det['prompt_topic'] = [prompt_topic_map.get(r.get('prompt'), "general") for r in all_responses]
    else:
        # LLM-based structured analysis: call analyze_with_llm concurrently for each response
        enriched_rows = []
        logger.info("Running LLM-based structured analysis for each response (this will call the LLM).")
        max_workers = max(1, Config.BATCH_SIZE)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(analyze_with_llm, r['response_text'], Config.BRAND, Config.COMPETITORS, Config.OPENAI_MODEL): r for r in all_responses}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="LLM analysis"):
                r = futures[fut]
                try:
                    parsed = fut.result()
                except Exception:
                    parsed = None
                if parsed:
                    citations = parsed.get('citations') or []
                    if isinstance(citations, str):
                        citations = [citations]
                    # compute sentiment fields with fallback
                    sentiment_label = parsed.get('sentiment') or "neutral"
                    sentiment_score = parsed.get('sentiment_score')
                    try:
                        sentiment_score = float(sentiment_score) if sentiment_score is not None else 0.0
                    except Exception:
                        sentiment_score = 0.0
                    position = parsed.get('brand_position')
                    # if position is missing or not numeric, try a heuristic fallback
                    if not position or not isinstance(position, (int, float)):
                        # fallback: detect list and find brand position
                        from .analysis import detect_list_type_and_items, find_brand_position
                        list_type, items = detect_list_type_and_items(r['response_text'])
                        if list_type in ("ordered", "unordered"):
                            pos = find_brand_position(items, Config.BRAND)
                            position = pos if pos is not None else None
                        else:
                            position = 1 if Config.BRAND.lower() in r['response_text'].lower() else None

                    enriched_rows.append({
                        "run_id": r.get("run_id"),
                        "prompt_text": r.get("prompt"),
                        "response_id": r.get("response_id"),
                        "response_text": r.get("response_text").replace("\n", " \\n "),
                        "list_type": "",  # structured JSON may not indicate list_type
                        "position": position,
                        "city_mentioned": ",".join(parsed.get('city_mentions') or []),
                        "sentiment_score": round(sentiment_score, 4),
                        "sentiment_label": sentiment_label,
                        "citations": ";".join(citations),
                        "prompt_topic": prompt_topic_map.get(r.get("prompt"), "general")
                    })
                else:
                    # fallback to minimal heuristic row in case of parse failure
                    from .analysis import detect_list_type_and_items, find_brand_position
                    ltype, items = detect_list_type_and_items(r['response_text'])
                    pos = find_brand_position(items, Config.BRAND) if items else (1 if Config.BRAND.lower() in r['response_text'].lower() else None)
                    # use simple sentiment
                    from .analysis import simple_sentiment_score
                    s_score, s_label = simple_sentiment_score(r['response_text'])
                    enriched_rows.append({
                        "run_id": r.get("run_id"),
                        "prompt_text": r.get("prompt"),
                        "response_id": r.get("response_id"),
                        "response_text": r.get("response_text").replace("\n", " \\n "),
                        "list_type": ltype,
                        "position": pos,
                        "city_mentioned": "",
                        "sentiment_score": round(s_score, 4),
                        "sentiment_label": s_label,
                        "citations": "",
                        "prompt_topic": prompt_topic_map.get(r.get("prompt"), "general")
                    })

        # convert to dataframe
        df_det = pd.DataFrame(enriched_rows)
    # --- Unified post-processing: ensure consistent 'position' and 'mentioned' detection ---
    def _parse_list_items(text):
        """Return (list_type, items) where list_type is 'ordered', 'unordered' or None."""
        if not text or not isinstance(text, str):
            return None, []
        # Normalize line breaks (the stored responses often have " \n " tokens)
        t = text.replace("\\\\n", "\n").replace(" \\n ", "\n")
        lines = [ln.rstrip() for ln in t.splitlines()]
        items = []
        list_type = None
        num_re = re.compile(r'^\s*(\d+)[\.\)]\s+')
        bullet_re = re.compile(r'^\s*[-\*\u2022]\s+')
        for ln in lines:
            if not ln or ln.isspace():
                continue
            mnum = num_re.match(ln)
            mbul = bullet_re.match(ln)
            if mnum:
                list_type = "ordered"
                content = num_re.sub('', ln).strip()
                items.append(content)
            elif mbul:
                if list_type is None:
                    list_type = "unordered"
                content = bullet_re.sub('', ln).strip()
                items.append(content)
            else:
                # continuation of previous item (append) OR standalone paragraph
                if items:
                    items[-1] = (items[-1] + " " + ln).strip()
                else:
                    # keep as single paragraph item if no list detected so far
                    items.append(ln.strip())
        # If we ended with only one item and there were blank-line separated paragraphs, split them
        if len(items) <= 1 and "\\n\\n" in t:
            parts = [p.strip() for p in t.split("\\n\\n") if p.strip()]
            if len(parts) > 1:
                items = parts
                list_type = list_type or "unordered"
        return list_type, items

    def _find_brand_position(items, brand):
        if not items:
            return None
        br = brand or ""
        if not br:
            return None
        brand_re = re.compile(r'\b' + re.escape(br) + r'\b', flags=re.I)
        for i, it in enumerate(items, start=1):
        # Remove markdown formatting for robust matching
            cleaned = re.sub(r'[\*\_`]', '', it)
            if brand_re.search(cleaned):
                return i
        return None
    # Ensure prompt_text exists
    if 'prompt_text' not in df_det.columns:
        if 'prompt' in df_det.columns:
            df_det['prompt_text'] = df_det['prompt']
        else:
            df_det['prompt_text'] = [''] * len(df_det)

    # Compute position and mentioned flags reliably for every response row
    list_types = []
    positions = []
    mentioned_flags = []
    brand = Config.BRAND or ""

    # ...existing code...

    for _, row in df_det.iterrows():
        raw = row.get('response_text') or ""
        txt = str(raw).replace(" \\n ", "\n").replace("\\\\n", "\n")
        # Try enhanced table extraction first
        items, brand_pos, competitors_mentioned, citations_by_brand = extract_table_items(
            txt, brand, competitors=Config.COMPETITORS
        )
        if brand_pos:
            pos = brand_pos
            mentioned = True
            ltype = "table"
        else:
        # fallback to list/paragraph logic
            ltype, list_items = _parse_list_items(txt)
            pos = None
            mentioned = False
            brand_re = re.compile(r'\b' + re.escape(brand) + r'\b', flags=re.I)
            if list_items and ltype in ("ordered", "unordered"):
                for i, it in enumerate(list_items, start=1):
                    if brand_re.search(it):
                        pos = i
                        mentioned = True
                        break
                if not mentioned:
                    mentioned = False
                    pos = None
            else:
                if brand_re.search(txt):
                    mentioned = True
                    pos = 1
                else:
                    mentioned = False
                    pos = None

    # Track competitors and citations for each response
        competitors_str = ",".join(competitors_mentioned)
        citations_str = ";".join(citations_by_brand.get(brand, []))

        list_types.append(ltype or "")
        positions.append(pos)
        mentioned_flags.append(mentioned)
    # Add these columns to your dataframe
        df_det.at[_, 'competitors_mentioned'] = competitors_str
        df_det.at[_, 'citations'] = citations_str

# Now assign columns (after the loop)
    df_det['list_type'] = list_types
    df_det['position'] = positions
    df_det['mentioned'] = mentioned_flags

# ...existing code...

    # Compute KPIs from df_det (consistent across modes)
    total = len(df_det)
    mentions = int(df_det['mentioned'].sum()) if 'mentioned' in df_det.columns else 0
    # numeric position values
    pos_vals = [p for p in df_det['position'].tolist() if p is not None and isinstance(p, (int, float))]
    avg_position = float(pd.Series(pos_vals).mean()) if pos_vals else None
    top3_count = sum(1 for p in pos_vals if p is not None and p <= 3)
    top3_share = (top3_count / total) if total else 0.0
    mention_rate = (mentions / total) if total else 0.0
    sent_pos = (df_det['sentiment_label'] == 'positive').sum() if 'sentiment_label' in df_det.columns else 0
    sent_neg = (df_det['sentiment_label'] == 'negative').sum() if 'sentiment_label' in df_det.columns else 0
    kpis = {
        "run_id": run_id,
        "mention_rate": round(mention_rate, 4),
        "avg_position": round(avg_position, 4) if avg_position is not None else "",
        "top3_share": round(top3_share, 4),
        "sent_pos_pct": round((sent_pos / total) if total else 0.0, 4),
        "sent_neg_pct": round((sent_neg / total) if total else 0.0, 4),
        "prompts_count": total
    }

    # Write detailed analysis CSV
    detf = outdir / "detailed_analysis.csv"
    df_det.to_csv(detf, index=False)
    logger.info(f"Wrote detailed analysis to {detf}")

    # Write KPIs
    kpisf = outdir / "kpis.csv"
    pd.DataFrame([kpis]).to_csv(kpisf, index=False)
    logger.info(f"Wrote kpis to {kpisf}")

    # Build domain & topic counters from final df_det (robust)
    domains_counter = Counter()
    topic_counter = Counter()

    # Extract domains from df_det['citations'] if present
    if 'citations' in df_det.columns:
        for c in df_det['citations'].dropna().astype(str).tolist():
            for part in c.split(';'):
                part = part.strip()
                if not part:
                    continue
                # normalize to domain using extract_domains helper
                doms = extract_domains([part])
                for d in doms:
                    domains_counter[d] += 1

    # Topics: fallback extraction from response_text if we don't already have strong topic signals
    if 'response_text' in df_det.columns:
        for txt in df_det['response_text'].astype(str).tolist():
            # naive tokenization for topic suggestions: longer alpha words
            words = re.findall(r'\w+', txt.lower())
            for w in words:
                if len(w) > 5 and w.isalpha():
                    topic_counter[w] += 1

    # Persist domain and topic summaries
    domsf = outdir / "domains_summary.csv"
    topf = outdir / "topics_summary.csv"
    pd.DataFrame(domains_counter.most_common(), columns=["domain", "count"]).to_csv(domsf, index=False)
    pd.DataFrame(topic_counter.most_common(200), columns=["token", "count"]).to_csv(topf, index=False)
    logger.info(f"Wrote domain summary: {domsf} ({len(domains_counter)} domains)")
    logger.info(f"Wrote topics summary: {topf} ({len(topic_counter)} tokens)")

    # Topic-wise competitor analysis
    topic_competitor = defaultdict(Counter)
    competitors = Config.COMPETITORS or []
    # Ensure columns exist
    if 'prompt_topic' not in df_det.columns:
        df_det['prompt_topic'] = df_det['prompt_text'].apply(lambda p: prompt_topic_map.get(p, "general") if p else "general")

    for _, row in df_det.iterrows():
        topic = row.get('prompt_topic') or "general"
        text = row.get('response_text') or ""
        for comp in competitors:
            if comp and comp.lower() in text.lower():
                topic_competitor[topic][comp] += 1

    rows = []
    for topic, counter in topic_competitor.items():
        for comp, cnt in counter.items():
            rows.append({'topic': topic, 'competitor': comp, 'count': cnt})
    pd.DataFrame(rows).to_csv(outdir / "topic_competitor_counts.csv", index=False)
        # --- Domain by Topic summaries (topic -> domains counts) ---
    domain_by_topic = {}
    if 'citations' in df_det.columns:
        for _, row in df_det.iterrows():
            topic = row.get('prompt_topic') or "general"
            cit_field = row.get('citations') or ""
            if not isinstance(cit_field, str):
                cit_field = str(cit_field)
            for part in cit_field.split(';'):
                part = part.strip()
                if not part:
                    continue
                # Use extract_domains helper to normalize domain strings (expects imports in analysis.py)
                try:
                    doms = extract_domains([part])
                except Exception:
                    doms = []
                for d in doms:
                    if not d:
                        continue
                    domain_by_topic.setdefault(topic, {}).setdefault(d, 0)
                    domain_by_topic[topic][d] += 1

    # Write domain_by_topic.csv (topic, domain, count)
    domain_by_topic_rows = []
    for topic, doms in domain_by_topic.items():
        for d, cnt in doms.items():
            domain_by_topic_rows.append({'topic': topic, 'domain': d, 'count': cnt})
    if domain_by_topic_rows:
        pd.DataFrame(domain_by_topic_rows).sort_values(['topic', 'count'], ascending=[True, False]) \
            .to_csv(outdir / 'domain_by_topic.csv', index=False)
        logger.info("Wrote domain_by_topic.csv with %d rows", len(domain_by_topic_rows))
    else:
        pd.DataFrame(columns=['topic', 'domain', 'count']).to_csv(outdir / 'domain_by_topic.csv', index=False)
        logger.info("Wrote empty domain_by_topic.csv")

    # Build domain_top10_per_topic.csv (topic, rank, domain, count)
    top10_rows = []
    for topic, doms in domain_by_topic.items():
        sorted_doms = sorted(doms.items(), key=lambda x: x[1], reverse=True)[:10]
        for rank, (d, cnt) in enumerate(sorted_doms, start=1):
            top10_rows.append({'topic': topic, 'rank': rank, 'domain': d, 'count': cnt})
    if top10_rows:
        pd.DataFrame(top10_rows).to_csv(outdir / 'domain_top10_per_topic.csv', index=False)
        logger.info("Wrote domain_top10_per_topic.csv with %d rows", len(top10_rows))
    else:
        pd.DataFrame(columns=['topic', 'rank', 'domain', 'count']).to_csv(outdir / 'domain_top10_per_topic.csv', index=False)
        logger.info("Wrote empty domain_top10_per_topic.csv")

    logger.info(f"Wrote topic competitor counts to {outdir / 'topic_competitor_counts.csv'}")

    

    # Citation crawling (optional)
    if Config.CRAWL_CITATIONS:
        logger.info("Crawling cited URLs to enrich citation metadata (this may be slow).")
        # collect unique cited URLs that look like URLs
        cited = set()
        if 'citations' in df_det.columns:
            for c in df_det['citations'].dropna().astype(str).tolist():
                for part in c.split(';'):
                    part = part.strip()
                    if not part:
                        continue
                    # if part looks like bare domain, prefer to fetch with https://
                    if not re.match(r'^https?://', part, flags=re.I):
                        if '/' in part and '.' in part:
                            url = part if part.startswith("http") else ("https://" + part)
                        else:
                            url = "https://" + part
                    else:
                        url = part
                    cited.add(url)

        to_fetch = [x for x in cited if x.strip()]
        metas = []
        if to_fetch:
            max_workers = min(6, max(1, Config.BATCH_SIZE))
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futures = {ex.submit(fetch_metadata, u): u for u in to_fetch}
                for fut in tqdm(as_completed(futures), total=len(futures), desc="Crawling citations"):
                    u = futures[fut]
                    try:
                        metas.append(fut.result())
                    except Exception:
                        metas.append({'url': u, 'title': '', 'description': '', 'status': 'error'})
            pd.DataFrame(metas).to_csv(outdir / 'citations_enriched.csv', index=False)
            logger.info(f"Wrote citation metadata to {outdir / 'citations_enriched.csv'}")
        else:
            logger.info("No URLs found to crawl for citation enrichment.")

    logger.info("Pipeline finished. Outputs written to %s", outdir)


if __name__ == "__main__":
    run()
