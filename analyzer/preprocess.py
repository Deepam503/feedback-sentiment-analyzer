"""Step 1: clean the raw text before it goes to the model."""
import re


def clean_text(text):
    """Lowercase, remove links and odd symbols, and tidy the spaces.

    We keep words like "not" and "no" on purpose, because they change
    the meaning ("not good" is very different from "good").
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+", " ", text)      # remove links
    text = re.sub(r"[^a-z0-9'\s]", " ", text)      # keep letters, digits, apostrophes
    text = re.sub(r"\s+", " ", text).strip()       # collapse extra spaces
    return text
