import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

BASE = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE, "data", "app.db")
UPLOAD_DIR = os.path.join(BASE, "uploads")
