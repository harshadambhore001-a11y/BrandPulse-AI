import re

def clean_text(text):
    """Normalize text consistently during model training and prediction."""
    text = str(text).lower()
    text = re.sub(r"https?://\\S+|www\\.\\S+|@\\w+|#", " ", text)
    text = re.sub(r"[^a-z0-9\\s']", " ", text)
    return re.sub(r"\\s+", " ", text).strip()
