import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
MODEL_DIR = os.path.join(BASE_DIR, "model")
CACHE_FILE = os.path.join(MODEL_DIR, "data.csv")

APP_TITLE = "Stock Price Prediction using Twitter Dataset"
DEFAULT_ROWS = 600

# palette
NAVY, SLATE, SLATE_HOVER = "#0f172a", "#1e293b", "#334155"
BG, CARD, BORDER = "#f1f5f9", "#ffffff", "#e2e8f0"
ACCENT, ACCENT_DARK = "#6366f1", "#4f46e5"
GREEN, RED, AMBER, MUTED, TEXT = "#10b981", "#ef4444", "#f59e0b", "#94a3b8", "#0f172a"
MODEL_COLORS = ["#6366f1", "#10b981", "#f59e0b", "#ec4899", "#06b6d4"]
FONT = "Segoe UI"
