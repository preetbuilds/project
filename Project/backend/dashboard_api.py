# backend/dashboard_api.py
import os
from pathlib import Path
from flask import Flask, jsonify, send_file, request, abort
from flask_cors import CORS
import pandas as pd
import json

app = Flask(__name__)
CORS(app)

OUTDIR = Path(__file__).resolve().parents[0] / "outputs"  # adjust if your outputs path differs

def _read_csv(name):
    p = OUTDIR / name
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None

@app.get("/api/kpis")
def get_kpis():
    df = _read_csv("kpis.csv")
    if df is None:
        return jsonify({"error": "kpis.csv not found"}), 404
    return jsonify(json.loads(df.to_json(orient="records")))

@app.get("/api/detailed")
def get_detailed():
    df = _read_csv("detailed_analysis.csv")
    if df is None:
        return jsonify({"error":"detailed_analysis.csv not found"}), 404
    # simple pagination params
    page = int(request.args.get("page", 1))
    per = int(request.args.get("per", 25))
    start = (page-1) * per
    records = json.loads(df.fillna("").to_json(orient="records"))
    return jsonify({
        "page": page,
        "per": per,
        "total": len(records),
        "rows": records[start:start+per]
    })

@app.get("/api/domains")
def get_domains():
    df = _read_csv("domains_summary.csv")
    if df is None:
        return jsonify([]) 
    return jsonify(json.loads(df.fillna("").to_json(orient="records")))

@app.get("/api/topics")
def get_topics():
    df = _read_csv("topics_summary.csv")
    if df is None:
        return jsonify([])
    return jsonify(json.loads(df.fillna("").to_json(orient="records")))

@app.get("/api/topic-competitor")
def get_topic_competitor():
    df = _read_csv("topic_competitor_ranking.csv")
    if df is None:
        return jsonify([])
    return jsonify(json.loads(df.fillna("").to_json(orient="records")))

@app.get("/api/domain-by-topic")
def get_domain_by_topic():
    df = _read_csv("domain_by_topic.csv")
    if df is None:
        return jsonify([])
    return jsonify(json.loads(df.fillna("").to_json(orient="records")))

@app.get("/api/trending")
def get_trending():
    p = OUTDIR / "trending_topics.json"
    if p.exists():
        return jsonify(json.loads(p.read_text(encoding="utf-8")))
    # fallback to csv
    df = _read_csv("trending_topics.csv")
    if df is not None:
        return jsonify(json.loads(df.fillna("").to_json(orient="records")))
    return jsonify([])

# optional: download raw CSV
@app.get("/api/download/<path:fname>")
def download(fname):
    p = OUTDIR / fname
    if not p.exists():
        return abort(404)
    return send_file(p, as_attachment=True)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("DASHBOARD_API_PORT", 5001)))
