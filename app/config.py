from pathlib import Path
import os
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')
RAW, PROCESSED, DOCUMENTS, MODELS, REPORTS = [ROOT / p for p in ('data/raw','data/processed','data/documents','models','reports')]
for p in (RAW, PROCESSED, DOCUMENTS, MODELS, REPORTS): p.mkdir(parents=True, exist_ok=True)
