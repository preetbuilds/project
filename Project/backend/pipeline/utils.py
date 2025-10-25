import hashlib, time, logging, os, csv
from datetime import datetime
logger = logging.getLogger(__name__)

def make_run_id():
    return datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
