"""Step 3: store predictions in SQLite and analyse them with Pandas."""
import sqlite3
import pandas as pd

DB_PATH = "feedback.db"


def get_connection(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS feedback (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               text TEXT NOT NULL,
               sentiment TEXT NOT NULL,
               confidence REAL,
               source_file TEXT,
               created_at TEXT DEFAULT CURRENT_TIMESTAMP
           )"""
    )
    return conn


def save_predictions(conn, texts, results, source_file):
    rows = [(t, label, conf, source_file) for t, (label, conf) in zip(texts, results)]
    conn.executemany(
        "INSERT INTO feedback (text, sentiment, confidence, source_file) VALUES (?, ?, ?, ?)", rows
    )
    conn.commit()
    return len(rows)


def load_feedback(conn):
    return pd.read_sql_query(
        "SELECT id, text, sentiment, confidence, source_file, created_at FROM feedback", conn
    )


def sentiment_summary(conn):
    """Count of feedback per sentiment, with percentages."""
    df = load_feedback(conn)
    if df.empty:
        return df
    summary = df.groupby("sentiment").size().reset_index(name="count")
    summary["percent"] = (summary["count"] / summary["count"].sum() * 100).round(1)
    return summary
