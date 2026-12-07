# Customer Feedback & Sentiment Analyzer (prototype)

A small Python prototype that classifies customer feedback as **positive, neutral or
negative**, stores the results in SQLite, and summarises them with Pandas.

> **Status:** basic prototype for learning and demonstration. The training data is tiny,
> so the model is weak. It is not production software.

## What it does

1. **Clean** text (lowercase, remove links and symbols; keeps words like "not").
2. **Train** a Scikit-learn pipeline: TF-IDF features (single words and word pairs) +
   Logistic Regression.
3. **Evaluate** on hand-written examples that were never used for training.
4. **Predict** sentiment (with a confidence score) for new feedback in a CSV file.
5. **Store** predictions in SQLite and **summarise** counts per sentiment with Pandas.

## Project structure

```
analyzer/
  preprocess.py   # text cleaning
  model.py        # train / evaluate / save / predict
  database.py     # SQLite storage + Pandas summary
main.py                    # command-line interface
make_sample_data.py        # generates template-based extra training data
sample_data/
  labeled_feedback.csv     # 90 hand-written labelled sentences
  synthetic_feedback.csv   # 450 template-generated sentences (training only)
  new_feedback.csv         # 12 unlabelled sentences to try predictions on
tests/test_analyzer.py     # unit tests
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate        # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Usage

```
python make_sample_data.py                              # regenerates the synthetic data
python main.py train                                    # train and show accuracy
python main.py predict sample_data/new_feedback.csv     # classify new feedback
python main.py list                                     # show saved predictions
python main.py summary                                  # counts per sentiment
python main.py export                                   # write output/feedback.csv
python -m unittest discover tests                       # run tests
```

Your own CSV needs a column named `text`. To train on your own labelled data, use a CSV
with `text` and `label` columns (`positive`, `neutral`, `negative`) and run
`python main.py train --data your_file.csv`.

## Honest results and limitations

- With only the 90 hand-written examples, accuracy on held-out text was about **0.28**,
  which is close to random for three classes.
- Adding 450 **template-generated** sentences for training only raised accuracy on the
  held-out hand-written examples to about **0.63** (27 test sentences, so the number is
  rough and will change if the data or split changes).
- The synthetic sentences are repetitive and not real customer feedback. They teach the
  model basic sentiment words but do not make it reliable.
- The model struggles with sarcasm, mixed opinions, spelling mistakes and any topic or
  wording it has not seen. Neutral vs. mildly positive/negative is the hardest split.
- Only English text is supported.
- **To improve it:** train on a larger real labelled dataset (for example public product
  review datasets), compare more models, use cross-validation, and add a review step
  where a person corrects wrong predictions.
