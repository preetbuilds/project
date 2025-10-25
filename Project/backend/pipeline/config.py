import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY","")
    BRAND = os.getenv("BRAND","Cred")
    COMPETITORS = [c.strip() for c in os.getenv("COMPETITORS","").split(",") if c.strip()]
    DOMAIN_CSV = os.getenv("DOMAIN_CSV","/mnt/data/CRED_Domain_Questions.csv")
    QUESTIONS_CSV = os.getenv("QUESTIONS_CSV","/mnt/data/CRED_Questions.csv")
    NUM_RESPONSES = int(os.getenv("NUM_RESPONSES","3"))
    ANALYSIS_MODE = os.getenv('ANALYSIS_MODE','heuristic')
    CACHE_ENABLED = os.getenv('CACHE_ENABLED','true').lower() in ('1','true','yes')
    BATCH_SIZE = int(os.getenv('BATCH_SIZE','8'))
    CRAWL_CITATIONS = os.getenv('CRAWL_CITATIONS','false').lower() in ('1','true','yes')
    OPENAI_MODEL = os.getenv('OPENAI_MODEL','gpt-4.1')
    FOLLOW_UPS = int(os.getenv("FOLLOW_UPS","1"))
    USE_MOCK = os.getenv("USE_MOCK","true").lower() in ("1","true","yes")
    OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR","backend/outputs"))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
