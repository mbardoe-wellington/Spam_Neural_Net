
# Spam Classifier in Python (Bottom-Up Build)

This handout walks you through building a spam/ham text classifier **one small working piece at a time**.  
You will start with “can I read my data?” and end with a trained model, evaluation, feature inspection, and misclassified-message printing.

You can treat this like a checklist. After every step, **run your code** and confirm the expected output before moving on.

---

## What you are building

A full program that:

1. Loads a CSV file with columns `text` and `label`
2. Converts labels into numbers (spam = 1, ham = 0)
3. Splits data into training/testing sets
4. Turns messages into numeric features using TF‑IDF
5. Trains a neural network classifier (MLP)
6. Evaluates performance (confusion matrix + classification report)
7. Prints:
   - top “spam-driving” and “ham-driving” n-grams
   - misclassified messages (with predicted probabilities)

---

## Folder + file setup

Recommended structure:

```
your-project/
  main.py
  data/
    spam_ham_dataset.csv
```

Your CSV must have **two columns**:

- `text` (the message)
- `label` (spam/ham, or 1/0, or true/false, etc.)

---

## Step 0 — Minimal run check

Create `main.py`:

```python
def main():
    print("Hello, classifier!")

if __name__ == "__main__":
    main()
```

Run it:

```bash
python main.py
```

Expected output:

```
Hello, classifier!
```

If this does not work, stop and fix your Python environment first.

---

## Step 1 — Import what you need

Replace your file with:

```python
import csv
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, classification_report

def main():
    print("Imports successful.")

if __name__ == "__main__":
    main()
```

Run it. If you see an import error, install dependencies:

```bash
python -m pip install numpy scikit-learn
```

---

## Step 2 — Normalize labels (small, testable function)

Add the function:

```python
def normalize_label(x: str) -> int:
    s = str(x).strip().lower()
    if s in {"spam", "1", "true", "yes"}:
        return 1
    if s in {"ham", "not spam", "0", "false", "no"}:
        return 0
    return int(s)
```

### Quick test (do this before loading any CSV)

In `main()` add:

```python
print(normalize_label("spam"))
print(normalize_label("ham"))
print(normalize_label("Yes"))
print(normalize_label("0"))
```

Expected output:

```
1
0
1
0
```

If your dataset uses different label text, edit the sets in `normalize_label`.

---

## Step 3 — Load the CSV safely

Now add:

```python
def load_csv(path: str):
    texts = []
    labels = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "text" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError("CSV must have columns named 'text' and 'label'.")

        for row in reader:
            text = row.get("text")
            label = row.get("label")

            # skip blank rows safely
            if text is None or label is None:
                continue
            text = text.strip()
            label = str(label).strip()
            if text == "" or label == "":
                continue

            texts.append(text)
            labels.append(normalize_label(label))

    return texts, labels
```

### Test the loader

In `main()`:

```python
X, y = load_csv("data/spam_ham_dataset.csv")
print("Loaded messages:", len(X))
print("First message:", X[0][:80])
print("First label:", y[0])
```

What you’re checking:

- It loads without crashing
- You get a reasonable number of messages
- Labels are 0/1 integers

---

## Step 4 — Train/test split (first ML “workflow” step)

In `main()` after loading:

```python
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train size:", len(X_train))
print("Test size:", len(X_test))
print("Train spam rate:", y_train.mean())
print("Test spam rate:", y_test.mean())
```

Why `stratify=y` matters: it keeps the spam/ham proportions similar in train and test.

---

## Step 5 — Vectorize text with TF‑IDF (inspect what it creates)

Before using a Pipeline, build a vectorizer and inspect its output.

Add:

```python
vec = TfidfVectorizer(
    lowercase=True,
    max_features=3000,
    ngram_range=(1, 2),
    min_df=2
)

X_train_tfidf = vec.fit_transform(X_train)
X_test_tfidf = vec.transform(X_test)

print("TF-IDF train matrix shape:", X_train_tfidf.shape)
print("Example feature:", vec.get_feature_names_out()[0])
```

Key ideas:

- **TF‑IDF** turns text into a numeric matrix.
- Each column is a word or 2‑word phrase (n‑gram).
- Each row is a message.

If the matrix shape is `(n_messages, n_features)`, you are on track.

---

## Step 6 — Train a classifier (MLP) on the TF‑IDF data

An MLP classifier is a type of neural network that learns patterns by combining many small weighted calculations.

It works like this:

- It takes numeric inputs (like TF-IDF scores from text).
- It passes them through a hidden layer of neurons.
- Each neuron computes a weighted sum of inputs.
- A nonlinear activation function (like ReLU) transforms that sum.
- The network combines those hidden values to produce a final prediction.
- It learns by adjusting weights to reduce mistakes.

In simple terms:

An MLP is a flexible function that learns how to combine features to make better predictions.

Add to your `main()` code:

```python
clf = MLPClassifier(
    hidden_layer_sizes=(64,),
    activation="relu",
    solver="adam",
    max_iter=25,
    random_state=43
)

clf.fit(X_train_tfidf, y_train)
y_pred = clf.predict(X_test_tfidf)

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification report:")
print(classification_report(y_test, y_pred, digits=3))
```

At this stage you have a working model, but the code is a little clunky because you must remember to call `fit_transform` and `transform` correctly.

---

## Step 7 — Use a Pipeline (cleaner, safer)

Replace your separate vectorizer/classifier code with one Pipeline:

```python
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        max_features=3000,
        ngram_range=(1, 2),
        min_df=2
    )),
    ("mlp", MLPClassifier(
        hidden_layer_sizes=(64,),
        activation="relu",
        solver="adam",
        max_iter=25,
        random_state=43
    ))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification report:")
print(classification_report(y_test, y_pred, digits=3))
```

Why this is better:

- The pipeline ensures the same TF‑IDF settings are used for training and testing.
- It prevents common bugs (like accidentally fitting the vectorizer on the test data).

---

## Step 8 — Print misclassified messages (debug the model)

Add:

```python
def print_misses(X_test, y_test, y_pred, probs):
    print("\nMisclassified messages:\n")

    for text, true_label, pred_label, prob in zip(X_test, y_test, y_pred, probs):
        if true_label != pred_label:
            print("=" * 60)
            print(f"True label: {true_label}")
            print(f"Predicted:  {pred_label}")
            print(f"Spam probability: {prob:.4f}")
            print("Message:")
            print(text)
```

Then in `main()` after evaluation:

```python
probs = model.predict_proba(X_test)[:, 1]
print_misses(X_test, y_test, y_pred, probs)
```

What to look for:

- Are the “misses” weird messages? Very short? Very long?
- Are there spam messages that look like normal conversation?
- Are there ham messages that contain “spammy” phrases?

---

## Step 9 — Print “top features” (a peek inside the model)

Neural networks don’t have a single simple “coefficient” like logistic regression.  
But you can approximate feature “importance” by multiplying weights across layers.

Add:

```python
def print_top_features(importance, feature_names, top_n=20):
    top_spam = np.argsort(importance)[-1*top_n:][::-1]
    top_ham  = np.argsort(importance)[:top_n]

    print("\nTop spam-driving n-grams:")
    for i in top_spam:
        print(f"{feature_names[i]:<25} {importance[i]:.5f}")

    print("\nTop ham-driving n-grams:")
    for i in top_ham:
        print(f"{feature_names[i]:<25} {importance[i]:.5f}")
```

Then in `main()` after training:

```python
vec = model.named_steps["tfidf"]
mlp = model.named_steps["mlp"]

feature_names = vec.get_feature_names_out()

W = mlp.coefs_[0]          # (n_features, n_hidden)
V = mlp.coefs_[1].ravel()  # (n_hidden,)
importance = np.sum(W * V, axis=1)  # (n_features,)

print_top_features(importance, feature_names, top_n=20)
```

Interpretation:

- Higher “importance” means the feature tends to push predictions toward spam.
- Lower “importance” (more negative) tends to push predictions toward ham.

This is an approximation, but it is useful for debugging and understanding.

---

## Final assembled program

Below is a complete version that matches the structure you are working toward.  
If you are stuck, compare your file to this, but try to build step-by-step first.

```python
import csv
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, classification_report


def normalize_label(x: str) -> int:
    s = str(x).strip().lower()
    if s in {"spam", "1", "true", "yes"}:
        return 1
    if s in {"ham", "not spam", "0", "false", "no"}:
        return 0
    return int(s)


def load_csv(path: str):
    texts = []
    labels = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "text" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError("CSV must have columns named 'text' and 'label'.")

        for row in reader:
            text = row.get("text")
            label = row.get("label")

            if text is None or label is None:
                continue
            text = text.strip()
            label = str(label).strip()
            if text == "" or label == "":
                continue

            texts.append(text)
            labels.append(normalize_label(label))

    return texts, labels


def print_misses(X_test, y_test, y_pred, probs):
    print("\nMisclassified messages:\n")
    for text, true_label, pred_label, prob in zip(X_test, y_test, y_pred, probs):
        if true_label != pred_label:
            print("=" * 60)
            print(f"True label: {true_label}")
            print(f"Predicted:  {pred_label}")
            print(f"Spam probability: {prob:.4f}")
            print("Message:")
            print(text)


def print_top_features(importance, feature_names, top_n=20):
    top_spam = np.argsort(importance)[-1*top_n:][::-1]
    top_ham  = np.argsort(importance)[:top_n]

    print("\nTop spam-driving n-grams:")
    for i in top_spam:
        print(f"{feature_names[i]:<25} {importance[i]:.5f}")

    print("\nTop ham-driving n-grams:")
    for i in top_ham:
        print(f"{feature_names[i]:<25} {importance[i]:.5f}")


def main():
    X, y = load_csv("data/spam_ham_dataset.csv")
    y = np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            max_features=3000,
            ngram_range=(1, 2),
            min_df=2
        )),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            solver="adam",
            max_iter=25,
            random_state=43
        ))
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=3))

    vec = model.named_steps["tfidf"]
    mlp = model.named_steps["mlp"]

    feature_names = vec.get_feature_names_out()
    W = mlp.coefs_[0]
    V = mlp.coefs_[1].ravel()
    importance = np.sum(W * V, axis=1)

    print_top_features(importance, feature_names, top_n=20)

    probs = model.predict_proba(X_test)[:, 1]
    print_misses(X_test, y_test, y_pred, probs)


if __name__ == "__main__":
    main()
```

---

## Extension challenges (optional)

1. **Add a command-line argument** for the CSV path (use `argparse`).
2. **Tune hyperparameters**:
   - `max_features`, `ngram_range`, `hidden_layer_sizes`, `max_iter`
3. **Add a decision threshold** (predict spam if probability >= threshold).
4. **Save and load the trained model** (use `joblib`).
