"""Generate extra TEMPLATE-BASED training sentences (synthetic).

These are simple, repetitive sentences built from word lists. They help the model
learn basic sentiment words, but they are NOT real customer feedback.
Real accuracy must be measured on real, hand-written or real-world text.
"""
import csv
import random

random.seed(42)

NOUNS = ["product", "delivery", "service", "app", "food", "packaging", "support team",
         "room", "website", "quality", "price", "staff", "checkout", "update", "design"]
POS = ["great", "excellent", "amazing", "fantastic", "wonderful", "brilliant", "superb",
       "lovely", "perfect", "outstanding", "impressive", "good", "fast", "helpful", "friendly"]
NEG = ["terrible", "awful", "horrible", "poor", "disappointing", "useless", "broken",
       "bad", "dirty", "slow", "rude", "annoying", "unreliable", "overpriced", "worthless"]
NEU = ["okay", "average", "fine", "as expected", "standard", "normal", "acceptable", "ordinary"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

POS_T = ["The {n} was {a}", "{A} {n}, I am very happy", "I love the {n}, it is {a}",
         "Really {a} {n} and I would recommend it", "The {n} is {a} and works well",
         "Very {a} {n}, thank you", "I am satisfied, the {n} was {a}", "Such a {a} {n}"]
NEG_T = ["The {n} was {a}", "{A} {n}, I am very unhappy", "I hate the {n}, it is {a}",
         "Really {a} {n} and I would not recommend it", "The {n} is {a} and does not work",
         "Very {a} {n}, never again", "The {n} was not good", "Not happy with the {n}",
         "I am disappointed, the {n} was {a}", "Such a {a} {n}"]
NEU_T = ["The {n} is {a}", "I used the {n} on {d}", "The {n} arrived on {d}",
         "I contacted the {n} about my order", "The {n} was {a}, nothing more to say",
         "I checked the {n} on {d}", "My experience with the {n} was {a}"]


def make(templates, adjectives, label, count):
    rows = set()
    tries = 0
    while len(rows) < count and tries < 20000:
        tries += 1
        t = random.choice(templates)
        a = random.choice(adjectives)
        n = random.choice(NOUNS)
        d = random.choice(DAYS)
        text = t.format(n=n, a=a, A=a.capitalize(), d=d)
        rows.add(text[0].upper() + text[1:])
    return [(r, label) for r in rows]


rows = make(POS_T, POS, "positive", 150) + make(NEG_T, NEG, "negative", 150) + make(NEU_T, NEU, "neutral", 150)
random.shuffle(rows)
with open("sample_data/synthetic_feedback.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, quoting=csv.QUOTE_ALL)
    w.writerow(["text", "label"])
    w.writerows(rows)
print(f"Wrote {len(rows)} synthetic rows to sample_data/synthetic_feedback.csv")
