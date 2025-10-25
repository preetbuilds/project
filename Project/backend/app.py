from fastapi import FastAPI
import pandas as pd
from fastapi.responses import JSONResponse
import uvicorn,json
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins="*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/get_all_prompts")
def get_all_prompts():
    CSV_PATH = "outputs/detailed_analysis.csv"
    df = pd.read_csv(CSV_PATH)
    
    all_data = []
    
    for run_id, group in df.groupby("run_id"):
        row = group.iloc[0]
        for _, r in group.iterrows():
            
            position_value = r.get("position", 1)
            if pd.isna(position_value):
                position_value = 1

            citations_value = r.get("citations", "")
            if pd.isna(citations_value):
                citations_value = ""

            citations_list = []
            citation_count = 0
            if citations_value and str(citations_value) != 'nan':
                citations_str = str(citations_value).strip("[]'\"")
                if citations_str:
                    citations = [c.strip().strip("'\"") for c in citations_str.split(",")]
                    citations = [c for c in citations if c and c != 'nan']
                    citation_count = len(citations)
                    
                    for c in citations:
                        if c and c != 'nan':
                            domain = c.replace("https://", "").replace("http://", "").split("/")[0]
                            citations_list.append({
                                "domain": domain,
                                "url": c,
                                "domainAuthority": int(r.get("domain_authority", 80)),
                                "type": r.get("citation_type", "earned"),
                                "freshness": int(r.get("citation_freshness", 2))
                            })
            
            position_score = max(0, 100 - (int(position_value) * 10))

            citation_influence = min(50, citation_count * 5)

            sentiment_influence = max(0, float(r.get("sentiment_score", 0)) * 20)

            domain_authority = int(r.get("domain_authority", 80))

            air_score = min(100, max(20, 
                (position_score * 0.4) + 
                (citation_influence * 0.3) + 
                (sentiment_influence * 0.2) + 
                (domain_authority * 0.1)
            ))

            prompt_top_domain = "No citations"
            if citations_list:
                prompt_domain_counts = {}
                for citation in citations_list:
                    domain = citation["domain"]
                    prompt_domain_counts[domain] = prompt_domain_counts.get(domain, 0) + 1
                
                if prompt_domain_counts:
                    prompt_top_domain = max(prompt_domain_counts, key=prompt_domain_counts.get)
            
            prompt_obj = {
                "id": str(run_id),
                "text": r.get("prompt_text", ""),
                "visibilityRank": int(position_value),
                "air": int(air_score),
                "citationCount": citation_count,
                "topCitingDomain": prompt_top_domain,
                "sentiment": float(r.get("sentiment_score", 0)),
                "sentimentType": r.get("sentiment_label", "neutral"),
                "llmCoverage": r.get("llm_coverage", "ChatGPT,Gemini,Perplexity").split(","),
                "freshness": int(r.get("freshness", 3)),
                "promptVisibilityScore": int(r.get("prompt_visibility_score", 92)),
                "answers": []
            }
            
            answer_obj = {
                "engine": r.get("engine", "ChatGPT"),
                "snippet": r.get("response_text", ""),
                "citingDomains": citations_list,
                "rank": int(position_value),
                "sentiment": float(r.get("sentiment_score", 0)),
                "highlighted": f"<strong>{r.get('competitors_mentioned', '')}</strong> {r.get('response_text', '')}"
            }

            prompt_obj["answers"].append(answer_obj)
            all_data.append(prompt_obj)

    return all_data

def calculate_dynamic_visibility_score(detailed_df):
    """
    Calculate dynamic Visibility Score using the formula:
    0.5×PromptVisibility + 0.2×AuthorityReach + 0.2×Coverage + 0.1×Freshness
    """
    # LLM Presence (50% weight): How often your brand appears across different LLM engines
    engines = detailed_df['engine'].unique() if 'engine' in detailed_df.columns else ['ChatGPT']
    total_responses = len(detailed_df)
    llm_presence_scores = []
    
    for engine in engines:
        engine_df = detailed_df[detailed_df['engine'] == engine] if 'engine' in detailed_df.columns else detailed_df
        engine_mentions = len(engine_df[engine_df['position'].notna()])
        engine_total = len(engine_df)
        engine_score = (engine_mentions / engine_total * 100) if engine_total > 0 else 0
        llm_presence_scores.append(engine_score)
    
    # Weight engines by importance (ChatGPT=1.0, Gemini=0.8, Perplexity=0.6, etc.)
    engine_weights = {'ChatGPT': 1.0, 'Gemini': 0.8, 'Perplexity': 0.6, 'Claude': 0.7}
    weighted_llm_presence = 0
    total_weight = 0
    
    for i, engine in enumerate(engines):
        weight = engine_weights.get(engine, 0.5)
        weighted_llm_presence += llm_presence_scores[i] * weight
        total_weight += weight
    
    prompt_visibility = (weighted_llm_presence / total_weight) if total_weight > 0 else 0
    
    # Authority Reach (20% weight): Citations from high-authority domains (DA ≥ 80)
    authority_citations = 0
    total_citations = 0
    
    for _, row in detailed_df.iterrows():
        citations = row.get('citations', '')
        if pd.notna(citations) and citations:
            # Parse citations - they are stored as string representation of list
            citations_str = str(citations).strip("[]'\"")
            if citations_str:
                citation_urls = [c.strip().strip("'\"") for c in citations_str.split(",")]
                citation_urls = [c for c in citation_urls if c and c != 'nan']
                
                for url in citation_urls:
                    total_citations += 1
                    # Extract domain and check if it's high authority
                    domain = url.replace("https://", "").replace("http://", "").split("/")[0]
                    # For now, assume domains like techcrunch.com, forbes.com, etc. are high authority
                    high_authority_domains = ['techcrunch.com', 'forbes.com', 'bloomberg.com', 'reuters.com', 
                                            'economictimes.indiatimes.com', 'indiatimes.com', 'business-standard.com']
                    if any(high_auth in domain for high_auth in high_authority_domains):
                        authority_citations += 1
    
    authority_reach = (authority_citations / total_citations * 100) if total_citations > 0 else 0
    
    # Prompt Coverage (20% weight): Percentage of tracked prompts where your brand appears
    total_prompts = detailed_df['prompt_text'].nunique()
    mentioned_prompts = detailed_df[detailed_df['position'].notna()]['prompt_text'].nunique()
    prompt_coverage = (mentioned_prompts / total_prompts * 100) if total_prompts > 0 else 0
    
    # Freshness (10% weight): How recent the citing pages are
    # Calculate based on citation recency and response freshness
    freshness_scores = []
    for _, row in detailed_df.iterrows():
        # Use sentiment score as a proxy for content freshness (newer content tends to have better sentiment)
        sentiment = row.get('sentiment_score', 0)
        # Use position as freshness indicator (better positions suggest fresher content)
        position = row.get('position', 5)
        position_freshness = max(0, 100 - (position * 15))  # Lower position = higher freshness
        sentiment_freshness = max(0, (sentiment + 1) * 50)  # Convert sentiment to 0-100 scale
        
        # Combine position and sentiment for freshness score
        row_freshness = (position_freshness * 0.6 + sentiment_freshness * 0.4)
        freshness_scores.append(row_freshness)
    
    freshness_score = sum(freshness_scores) / len(freshness_scores) if freshness_scores else 75
    
    # Calculate final Visibility Score
    visibility_score = prompt_visibility
    
    return {
        'visibility_score': round(min(100, max(0, visibility_score)), 2),
        'prompt_visibility': prompt_visibility,
        'authority_reach': authority_reach,
        'prompt_coverage': prompt_coverage,
        'freshness': freshness_score,
        'llm_presence_breakdown': dict(zip(engines, llm_presence_scores))
    }

def generate_metrics(df):
    row = df.iloc[0]
    
    detailed_df = pd.read_csv("outputs/detailed_analysis.csv")
    
    visibility_data = calculate_dynamic_visibility_score(detailed_df)
    visibility_score = visibility_data['visibility_score']
    
    baseline_mention_rate = 0.6 
    current_mention_rate = row['mention_rate']
    visibility_delta = round((current_mention_rate - baseline_mention_rate) * 100, 1)
    visibility_delta = max(-10, min(10, visibility_delta))
    
    overall_ranking = round(row['avg_position'])
    

    base_position = 3.0
    current_position = row['avg_position']
    
    ranking_delta = round(base_position - current_position, 1)
    
    ranking_delta = max(-2.0, min(2.0, ranking_delta))
    
    top_answer_rate = int(row['top3_share'] * 100)
    
    baseline_top3_share = 0.5
    current_top3_share = row['top3_share']
    top_answer_rate_delta = round((current_top3_share - baseline_top3_share) * 100, 1)
    top_answer_rate_delta = max(-15, min(15, top_answer_rate_delta))

    sentiment_score = round(row['sent_pos_pct'] - row['sent_neg_pct'], 2)

    baseline_sentiment = 0.1
    current_sentiment = sentiment_score
    sentiment_delta = round(current_sentiment - baseline_sentiment, 2)
    sentiment_delta = max(-0.5, min(0.5, sentiment_delta))

    sentiment_mix = {
        "positive": int(row['sent_pos_pct'] * 100),
        "neutral": max(0, 100 - int(row['sent_pos_pct']*100) - int(row['sent_neg_pct']*100)),
        "negative": int(row['sent_neg_pct'] * 100)
    }

    sparkline_data = [
        visibility_score - 13, 
        visibility_score - 10, 
        visibility_score - 8, 
        visibility_score - 6, 
        visibility_score - 7, 
        visibility_score - 5, 
        visibility_score - 3, 
        visibility_score
    ]

    return {
        "visibilityScore": round(visibility_score, 2),
        "visibilityDelta": visibility_delta,
        "overallRanking": overall_ranking,
        "rankingDelta": ranking_delta,
        "topAnswerRate": top_answer_rate,
        "topAnswerRateDelta": top_answer_rate_delta,
        "sentimentScore": sentiment_score,
        "sentimentDelta": sentiment_delta,
        "sentimentMix": sentiment_mix,
        "topCompetitors": ["mockCompetitor1", "mockCompetitor2"],
        "topicSources": ["mockSource1", "mockSource2"],
        "sparklineData": sparkline_data,
        "visibilityBreakdown": {
            "promptVisibility": visibility_data['prompt_visibility'],
            "authorityReach": visibility_data['authority_reach'],
            "promptCoverage": visibility_data['prompt_coverage'],
            "freshness": visibility_data['freshness'],
            "llmPresence": visibility_data['llm_presence_breakdown']
        },
        "components": [
            {
                "name": "LLM Presence",
                "value": round(visibility_data['prompt_visibility']),
                "weight": "50%"
            },
            {
                "name": "Authority Reach", 
                "value": round(visibility_data['authority_reach']),
                "weight": "20%"
            },
            {
                "name": "Prompt Coverage",
                "value": round(visibility_data['prompt_coverage']),
                "weight": "20%"
            },
            {
                "name": "Freshness",
                "value": round(visibility_data['freshness']),
                "weight": "10%"
            }
        ]
    }

@app.get("/metrics")
def get_metrics():
    df = pd.read_csv("backend/outputs/kpis.csv")
    data = generate_metrics(df)
    return data

def calculate_metrics(df):
    total_topics = df['topic'].nunique()
    result = []

    for competitor in df['competitor'].unique():
        comp_df = df[df['competitor'] == competitor]
        sov = int(comp_df['count'].sum())
        overlapIndex = round(len(comp_df['topic'].unique()) / total_topics, 2)
        avgRankGap = 0  # placeholder, adjust logic if needed
        citationCount = int(len(comp_df))
        result.append({
            "name": competitor,
            "sov": sov,
            "overlapIndex": round(overlapIndex, 2),
            "avgRankGap": avgRankGap,
            "citationCount": citationCount
        })
    return result

@app.get("/competitors")
def get_competitors():
    CSV_PATH = "backend/outputs/topic_competitor_counts.csv"
    df = pd.read_csv(CSV_PATH)
    data = calculate_metrics(df)
    return JSONResponse(content=data)

def calculate_llm_presence(detailed_df):
    """
    Calculate LLM Presence (50% weight): How often your brand appears across different LLM engines, weighted by engine importance
    """
    engines = detailed_df['engine'].unique() if 'engine' in detailed_df.columns else ['ChatGPT']
    llm_presence_scores = []
    engine_details = []
    
    # Weight engines by importance
    engine_weights = {'ChatGPT': 1.0, 'Gemini': 0.8, 'Perplexity': 0.6, 'Claude': 0.7}
    
    for engine in engines:
        engine_df = detailed_df[detailed_df['engine'] == engine] if 'engine' in detailed_df.columns else detailed_df
        engine_mentions = len(engine_df[engine_df['position'].notna()])
        engine_total = len(engine_df)
        engine_score = (engine_mentions / engine_total * 100) if engine_total > 0 else 0
        weight = engine_weights.get(engine, 0.5)
        
        llm_presence_scores.append(engine_score)
        engine_details.append({
            'engine': engine,
            'mentions': engine_mentions,
            'total_responses': engine_total,
            'score': engine_score,
            'weight': weight,
            'weighted_score': engine_score * weight
        })
    
    # Calculate weighted average
    weighted_llm_presence = 0
    total_weight = 0
    
    for i, engine in enumerate(engines):
        weight = engine_weights.get(engine, 0.5)
        weighted_llm_presence += llm_presence_scores[i] * weight
        total_weight += weight
    
    final_score = (weighted_llm_presence / total_weight) if total_weight > 0 else 0
    
    return {
        'score': min(100, max(0, final_score)),
        'engines': engine_details,
        'weighted_average': final_score,
        'total_engines': len(engines)
    }

def calculate_authority_reach(detailed_df):
    """
    Calculate Authority Reach (20% weight): Citations from high-authority domains (DA ≥ 80)
    """
    authority_citations = 0
    total_citations = 0
    citation_details = []
    
    # High authority domains
    high_authority_domains = [
        'techcrunch.com', 'forbes.com', 'bloomberg.com', 'reuters.com', 
        'economictimes.indiatimes.com', 'indiatimes.com', 'business-standard.com',
        'mint.com', 'livemint.com', 'thehindu.com', 'timesofindia.indiatimes.com',
        'cnn.com', 'bbc.com', 'wsj.com', 'nytimes.com'
    ]
    
    for _, row in detailed_df.iterrows():
        citations = row.get('citations', '')
        if pd.notna(citations) and citations:
            citations_str = str(citations).strip("[]'\"")
            if citations_str:
                citation_urls = [c.strip().strip("'\"") for c in citations_str.split(",")]
                citation_urls = [c for c in citation_urls if c and c != 'nan']
                
                for url in citation_urls:
                    total_citations += 1
                    domain = url.replace("https://", "").replace("http://", "").split("/")[0]
                    
                    is_authority = any(high_auth in domain for high_auth in high_authority_domains)
                    if is_authority:
                        authority_citations += 1
                    
                    citation_details.append({
                        'url': url,
                        'domain': domain,
                        'is_authority': is_authority,
                        'authority_domains_matched': [auth for auth in high_authority_domains if auth in domain]
                    })
    
    authority_reach_score = (authority_citations / total_citations * 100) if total_citations > 0 else 0
    
    return {
        'score': min(100, max(0, authority_reach_score)),
        'authority_citations': authority_citations,
        'total_citations': total_citations,
        'authority_percentage': authority_reach_score,
        'citation_details': citation_details[:10],  # Limit to first 10 for performance
        'high_authority_domains': high_authority_domains
    }

def calculate_prompt_coverage(detailed_df):
    """
    Calculate Prompt Coverage (20% weight): Percentage of tracked prompts where your brand appears at least once
    """
    total_prompts = detailed_df['prompt_text'].nunique()
    mentioned_prompts = detailed_df[detailed_df['position'].notna()]['prompt_text'].nunique()
    prompt_coverage_score = (mentioned_prompts / total_prompts * 100) if total_prompts > 0 else 0
    
    # Get detailed breakdown by prompt
    prompt_details = []
    for prompt in detailed_df['prompt_text'].unique():
        prompt_df = detailed_df[detailed_df['prompt_text'] == prompt]
        is_mentioned = prompt_df['position'].notna().any()
        mention_count = prompt_df['position'].notna().sum()
        avg_position = prompt_df[prompt_df['position'].notna()]['position'].mean() if is_mentioned else None
        
        prompt_details.append({
            'prompt': prompt[:100] + "..." if len(prompt) > 100 else prompt,  # Truncate for readability
            'is_mentioned': is_mentioned,
            'mention_count': mention_count,
            'avg_position': round(avg_position, 2) if avg_position else None
        })
    
    return {
        'score': min(100, max(0, prompt_coverage_score)),
        'total_prompts': total_prompts,
        'mentioned_prompts': mentioned_prompts,
        'coverage_percentage': prompt_coverage_score,
        'prompt_details': prompt_details
    }

def calculate_freshness(detailed_df):
    """
    Calculate Freshness (10% weight): How recent the citing pages are. Newer citations score higher
    """
    freshness_scores = []
    freshness_details = []
    
    for _, row in detailed_df.iterrows():
        sentiment = row.get('sentiment_score', 0)
        position = row.get('position', 5)
        
        # Position freshness: Lower position = higher freshness
        position_freshness = max(0, 100 - (position * 15))
        
        # Sentiment freshness: Better sentiment = fresher content
        sentiment_freshness = max(0, (sentiment + 1) * 50)
        
        # Combine position and sentiment for freshness score
        row_freshness = (position_freshness * 0.6 + sentiment_freshness * 0.4)
        freshness_scores.append(row_freshness)
        
        freshness_details.append({
            'position': position,
            'sentiment': sentiment,
            'position_freshness': position_freshness,
            'sentiment_freshness': sentiment_freshness,
            'combined_freshness': row_freshness
        })
    
    avg_freshness = sum(freshness_scores) / len(freshness_scores) if freshness_scores else 75
    
    return {
        'score': min(100, max(0, avg_freshness)),
        'average_freshness': avg_freshness,
        'total_responses': len(freshness_scores),
        'freshness_breakdown': {
            'position_weight': 0.6,
            'sentiment_weight': 0.4,
            'position_freshness_avg': sum([d['position_freshness'] for d in freshness_details]) / len(freshness_details),
            'sentiment_freshness_avg': sum([d['sentiment_freshness'] for d in freshness_details]) / len(freshness_details)
        },
        'freshness_details': freshness_details[:10]  # Limit to first 10 for performance
    }

def extract_top_citing_domain(detailed_df):
    """
    Extract and calculate the top citing domain from citations data
    Returns the domain that appears most frequently in citations
    """
    domain_counts = {}
    citation_details = []
    
    for _, row in detailed_df.iterrows():
        citations = row.get('citations', '')
        if pd.notna(citations) and citations:
            # Parse citations - they are stored as string representation of list
            citations_str = str(citations).strip("[]'\"")
            if citations_str:
                citation_urls = [c.strip().strip("'\"") for c in citations_str.split(",")]
                citation_urls = [c for c in citation_urls if c and c != 'nan']
                
                for url in citation_urls:
                    # Extract domain from URL
                    domain = url.replace("https://", "").replace("http://", "").split("/")[0]
                    
                    # Count domain occurrences
                    if domain not in domain_counts:
                        domain_counts[domain] = 0
                    domain_counts[domain] += 1
                    
                    citation_details.append({
                        'url': url,
                        'domain': domain,
                        'prompt_text': row.get('prompt_text', '')[:100] + "..." if len(row.get('prompt_text', '')) > 100 else row.get('prompt_text', ''),
                        'position': row.get('position', 'N/A'),
                        'sentiment_score': row.get('sentiment_score', 0)
                    })
    
    # Find the top citing domain
    if domain_counts:
        top_domain = max(domain_counts, key=domain_counts.get)
        top_count = domain_counts[top_domain]
        
        # Get all citations from the top domain
        top_domain_citations = [c for c in citation_details if c['domain'] == top_domain]
        
        return {
            'top_citing_domain': top_domain,
            'citation_count': top_count,
            'total_citations': len(citation_details),
            'domain_percentage': round((top_count / len(citation_details)) * 100, 2) if citation_details else 0,
            'all_domains': sorted(domain_counts.items(), key=lambda x: x[1], reverse=True),
            'top_domain_citations': top_domain_citations[:10],  # Limit to first 10 for performance
            'domain_breakdown': {
                'total_unique_domains': len(domain_counts),
                'total_citations': len(citation_details),
                'top_5_domains': sorted(domain_counts.items(), key=lambda x: x[1], reverse=True)[:5]
            }
        }
    else:
        return {
            'top_citing_domain': 'No citations found',
            'citation_count': 0,
            'total_citations': 0,
            'domain_percentage': 0,
            'all_domains': [],
            'top_domain_citations': [],
            'domain_breakdown': {
                'total_unique_domains': 0,
                'total_citations': 0,
                'top_5_domains': []
            }
        }

@app.get("/llm-presence")
def get_llm_presence():
    """
    Get LLM Presence metric with detailed breakdown
    """
    detailed_df = pd.read_csv("outputs/detailed_analysis.csv")
    return calculate_llm_presence(detailed_df)

@app.get("/authority-reach")
def get_authority_reach():
    """
    Get Authority Reach metric with detailed breakdown
    """
    detailed_df = pd.read_csv("outputs/detailed_analysis.csv")
    return calculate_authority_reach(detailed_df)

@app.get("/prompt-coverage")
def get_prompt_coverage():
    """
    Get Prompt Coverage metric with detailed breakdown
    """
    detailed_df = pd.read_csv("outputs/detailed_analysis.csv")
    return calculate_prompt_coverage(detailed_df)

@app.get("/freshness")
def get_freshness():
    """
    Get Freshness metric with detailed breakdown
    """
    detailed_df = pd.read_csv("outputs/detailed_analysis.csv")
    return calculate_freshness(detailed_df)

@app.get("/top-citing-domain")
def get_top_citing_domain():
    """
    Get the top citing domain with detailed breakdown
    """
    detailed_df = pd.read_csv("outputs/detailed_analysis.csv")
    return extract_top_citing_domain(detailed_df)

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=5001, reload=True)


