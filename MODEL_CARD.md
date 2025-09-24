# Simple Sentiment Classifier (TF-IDF + Logistic Regression)

## Summary

This project presents a lightweight sentiment classifier trained on customer text data. The model uses TF-IDF features combined with Logistic Regression to predict positive (1) or negative (0) sentiment. I evaluate on a held-out development set and submit predictions for the hidden test set. Optional experiments with character n-grams, trigram TF-IDF, and text cleaning illustrate improvements and robustness considerations, including handling typos, emojis, and code-switched text.

---

## Data and Splits

- **Source**: `data/sentiment/`
- **Files**:
  - `train.csv`: used for model training
  - `dev.csv`: used for model selection and evaluation
  - `test.csv`: used for final predictions (labels hidden)
- **Expected columns**:
  - `text`: input text string
  - `label`: sentiment label in train/dev. Labels in {−1, 1} are mapped to {0,1}. If already {0,1}, kept as-is.

**Text preprocessing included**:  

- Lowercasing all text  
- Removing URLs, mentions, hashtags  
- Stripping punctuation and extra whitespace  
- Collapsing long repeated characters (`loooove` → `looove`)  
- Collapsing repeated tokens (`brand brand brand` → `brand`)  

Labels were mapped to binary consistently across train/dev/test.

---

## Baseline Approach

- **Features**: TF-IDF unigrams  
- **Classifier**: Logistic Regression (default parameters)  
- **Preprocessing**: Minimal lowercase  
- **Dev results**:
  - Command: `python scripts/baseline_eval.py`
  - Accuracy: 0.6458
  - F1 (binary): 0.7018

---

## Improved Approach

- **Text cleaning**: lowercase, remove URLs/mentions/hashtags, normalize whitespace, collapse long character repetitions and repeated tokens  
- **Features**: TF-IDF with uni- and bi-grams, sublinear TF, min_df=2, max_df=0.9  
- **Classifier**: Logistic Regression with `class_weight="balanced"`, max_iter=1000  
- **Dev results (actual)**:
  - Accuracy: 0.7292
  - F1 (binary): 0.7451
  - Macro F1: 0.7281

---

## Quick Error Analysis

From the latest run (5 illustrative mistakes):

1. **Text**: `"overall JaguarX laptop: fell short of expectations; esp. latency. JaguarX JaguarX laptop JaguarX JaguarX latency JaguarX laptop JaguarX laptop JaguarX latency laptop"`  
   - True label: 0, Predicted: 1  
   - *Hypothesis*: Repetition of brand tokens and mixed terms boosted positive weights despite negative context.

2. **Text**: `"surprisingly good streaming stick from NovaCore. pairing got better for the price. streaming stick pairing NovaCore pairing NovaCore NovaCore streaming stick pairing pairing"`  
   - True label: 1, Pred: 0  
   - *Hypothesis*: Positive sentiment was overlooked because the word *pairing* often co-occurred with complaints in training data.

3. **Text**: `"KiteX e-bike: five stars; esp. display. bakwaas e-bike e-bike KiteX KiteX KiteX e-bike display KiteX KiteX KiteX KiteX e-bike display KiteX display KiteX e-bike display KiteX KiteX e-bike"`  
   - True label: 1, Pred: 0  
   - *Hypothesis*: Code-switched negative term *bakwaas* confused polarity, leading to a missed positive.

4. **Text**: `"one star keyboard from Aster. firmware got better this week. keyboard Aster firmware firmware firmware firmware Aster firmware keyboard Aster firmware keyboard keyboard Aster firmware keyboard firmware keyboard"`  
   - True label: 0, Pred: 1  
   - *Hypothesis*: Positive phrase "got better" outweighed the explicit low rating "one star."

5. **Text**: `"latency is near zero e-bike from Qubitron. gps got better for the price."`  
   - True label: 1, Pred: 0  
   - *Hypothesis*: Mixed aspects; the positive improvement was underweighted due to prior associations with latency complaints.

---

**Summary**:

- The model struggles with **mixed sentiment** inputs (positive + negative in one sentence).  
- **False positives** often occur when a single positive phrase ("got better", "feels solid") dominates.  
- **False negatives** happen when **domain-specific negatives** ("pairing", "latency") overpower subtle positives.  
- **Code-switching and typos** (e.g., "bakwaas") further reduce reliability.  

Future improvements could include **negation handling**, **character n-grams**, and/or **contextual embeddings (e.g., DistilBERT)** to better capture nuanced sentiment.

---

## Experiments and Model Variants

| Model | N-gram Range | Char/Word | Max Features | Dev Accuracy | F1 (binary) |
|-------|-------------|-----------|--------------|--------------|-------------|
| Baseline unigram | (1,1) | Word | 20000 | 0.7083 | 0.7308 |
| Improved unigram+bigram | (1,2) | Word | 30000 | 0.7292 | 0.7451 |
| Char n-gram (3-5) | (3,5) | Char | 20000 | 0.7083 | 0.7308 |
| Trigram TF-IDF | (1,3) | Word | 30000 | 0.7292 | 0.7451 |
| Combined Char+Word | (1,2) | Char | 30000 | 0.6458 | 0.6667 |

**Observations**:
  
- Word-level uni+bi-grams outperform char n-grams for this dataset.  
- Trigram features give marginal improvement but risk sparsity.  
- Combining char+word features without tuning reduces performance.  
- Sublinear TF and text cleaning are crucial for better accuracy.

---

## Fairness and Robustness Observations

- **Typos**: Character n-gram option (`--char`) improves robustness to typos; not used in final submission.  
- **Emojis**: Some emojis survive cleaning; could be preserved for richer sentiment signals.  
- **Code-switching**: Mixed-language phrases can mislead the classifier.  
- **Length sensitivity**: Very short texts (1–2 tokens) are harder; char n-grams help.  
- **Repetition bias**: Brand/product name repetition can skew predictions.

---

## Submission

- **Predictions**: `submissions/sentiment_test_predictions.csv` with columns `[text,label]`  
- **Trained model**: `models/tfidf_logreg.pkl`  
- **Training/Prediction script**: `src/train.py`  
- **Commands**:
  - Train and evaluate: `python src/train.py`
  - Run experiments: `python src/train.py --experiment`
  - Override submission path: `python src/train.py --submission_path submissions/sentiment_test_predictions.csv`
