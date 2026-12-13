from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"
NUM_CTX = 4096
MAX_TEXT_CHARS = 8000
SEEN_FILE = Path("data/seen.json")
OUTPUT_DIR = Path("output")
