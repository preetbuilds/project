# ProAnalyze — LLM Response Analyzer Pipeline

**Project name:** ProAnalyze

This repository contains a complete pipeline to:
- Feed domain prompts and brand-specific questions to an LLM (OpenAI by default).
- Collect responses (paragraphs or lists), extract citations, detect brand positioning, sentiment, and other KPIs.
- Produce CSV analysis files and a set of KPI metrics.
- Optional follow-up question generation for deeper analysis.
- A simple Flask backend to serve the analysis and a React frontend dashboard (scaffold) to visualize results.

**How this delivery works inside this environment**
This package includes a `USE_MOCK` demonstration mode which was run to generate sample outputs (because this execution environment has no internet access). To run live, you must set `USE_MOCK=false` and provide your `OPENAI_API_KEY` in the `.env` file.

## Quick start (local)

1. Clone or extract the zip and `cd` into the directory.
2. Create a virtualenv and install Python dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and set values (particularly `OPENAI_API_KEY`, `DOMAIN_CSV`, `QUESTIONS_CSV`, and toggles like `USE_MOCK`):
   ```bash
   cp .env.example .env
   # edit .env
   ```
4. Run the pipeline (mock/live depending on .env):
   ```bash
   python backend/pipeline/run_pipeline.py
   ```
   - This writes `backend/outputs/` with:
     - `raw_responses.csv`
     - `detailed_analysis.csv`
     - `kpis.csv`
5. Run the Flask backend (serves API for frontend):
   ```bash
   FLASK_APP=backend/app.py FLASK_ENV=1 flask run --port 5001
   ```
6. Run the frontend (React / Vite):
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

## Files of interest
- `backend/pipeline/run_pipeline.py` — main pipeline runner
- `backend/pipeline/llm_client.py` — OpenAI wrapper (and mock)
- `backend/pipeline/analysis.py` — NLP analysis & KPI computations
- `backend/outputs/` — generated CSV outputs
- `frontend/` — React code to display dashboard

## Notes
- Replace the mock with real OpenAI calls by setting `USE_MOCK=false` and providing an OpenAI API key.
- For production: add caching, async LLM batching, rate-limiting handling and resilience logic (retries/backoff).

Enjoy — the zip contains the full project.
