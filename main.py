"""Command-line entry point.

Usage:
    python main.py train                              # train on the sample data
    python main.py predict sample_data/new_feedback.csv   # classify new feedback
    python main.py list                               # show saved predictions
    python main.py summary                            # counts per sentiment
    python main.py export                             # write output/feedback.csv
"""
import argparse
import os

import pandas as pd

from analyzer.model import train_model, load_model, predict_texts
from analyzer.database import get_connection, save_predictions, load_feedback, sentiment_summary


def cmd_train(args):
    extra = args.extra if args.extra and os.path.exists(args.extra) else None
    accuracy, report, size, test_size = train_model(args.data, extra)
    print(f"Final model trained on {size} labelled examples.")
    print(f"Accuracy on {test_size} held-out hand-written examples: {accuracy:.2f}")
    print(report)
    print("Note: with a small dataset this number is only a rough guide.")
    print("Model saved to model.joblib")


def cmd_predict(args):
    df = pd.read_csv(args.path)
    if "text" not in df.columns:
        raise SystemExit("The CSV needs a 'text' column.")
    texts = df["text"].dropna().astype(str).tolist()
    model = load_model()
    results = predict_texts(model, texts)

    conn = get_connection(args.db)
    saved = save_predictions(conn, texts, results, os.path.basename(args.path))
    for text, (label, conf) in zip(texts, results):
        print(f"[{label:8s} {conf:.2f}] {text}")
    print(f"\nSaved {saved} predictions to {args.db}")


def cmd_list(args):
    df = load_feedback(get_connection(args.db))
    print("No feedback saved yet." if df.empty else df.to_string(index=False))


def cmd_summary(args):
    summary = sentiment_summary(get_connection(args.db))
    print("No feedback saved yet." if summary.empty else summary.to_string(index=False))


def cmd_export(args):
    df = load_feedback(get_connection(args.db))
    os.makedirs("output", exist_ok=True)
    df.to_csv("output/feedback.csv", index=False)
    print("Wrote output/feedback.csv")


def main():
    parser = argparse.ArgumentParser(description="Customer Feedback & Sentiment Analyzer (prototype)")
    parser.add_argument("--db", default="feedback.db", help="SQLite database file")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train the model from a labelled CSV")
    p.add_argument("--data", default="sample_data/labeled_feedback.csv")
    p.add_argument("--extra", default="sample_data/synthetic_feedback.csv",
                   help="extra training-only data (optional)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="classify feedback from a CSV with a 'text' column")
    p.add_argument("path")
    p.set_defaults(func=cmd_predict)

    sub.add_parser("list", help="show saved predictions").set_defaults(func=cmd_list)
    sub.add_parser("summary", help="count feedback per sentiment").set_defaults(func=cmd_summary)
    sub.add_parser("export", help="export predictions to CSV").set_defaults(func=cmd_export)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
