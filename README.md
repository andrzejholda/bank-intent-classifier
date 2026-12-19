# Bank Intent Classifier

A classifier for customer chats with a bank, written in Polish. It assigns each conversation to one of 6 topics (cards, transfers, loans, etc.). A system like this could route support requests to the right team automatically.

**Stack:** Python (pandas, scikit-learn, sentence-transformers), PostgreSQL, SQL, Power BI.

## Goal and assumptions

- **Task:** predict one of 6 categories for a whole conversation.
- **Model input:** customer messages only. The agent often names the problem itself ("the card has been blocked"), which would make the task easier. In practice a routing system mostly sees what the customer writes.
- **Evaluation:** 5-fold cross-validation repeated 3 times (15 runs), the same splits for both models. A single 80/20 split (106 test conversations) was used as a first check.
- **Language:** the dataset is in Polish and the embedding model is multilingual, which is closer to the reality of a Polish bank than an English-only demo.

## Data

The data is **fully synthetic**. It does not come from any bank and contains no real personal data. I generated it with a language model (Claude) using the prompts in `prompts/` (the prompts are in Polish because the data is in Polish).

| | |
|---|---|
| Conversations | 530 |
| Messages | 3,101 |
| Average messages per conversation | 5.9 |
| Mixed conversations (a thread from another category) | 73 (about 14%) |

**Categories** (names in the data are Polish):

| Category | English | Scope | Conversations |
|---|---|---|---|
| `karty` | Cards | blocking, lost card, limits, PIN, contactless payments | 80 |
| `przelewy_platnosci` | Transfers & payments | transfer not received, standing orders, BLIK, wrong account number | 90 |
| `kredyty_pozyczki` | Loans | application, instalment, early repayment, payment holiday | 90 |
| `konto_oplaty` | Account & fees | fees, statements, personal data changes, closing the account | 90 |
| `logowanie_bezpieczenstwo` | Login & security | mobile app, password, suspicious SMS, fraud | 90 |
| `reklamacje` | Complaints | unrecognised transaction, service complaints, appeals, complaint status | 90 |

**How the data was created:** for each category I generated 3 batches of conversations (30 each; the first batch for cards had 20). The prompts forced variety: different writing styles (formal, colloquial, typos, no Polish diacritics), different customer types, mixed conversations, and a share of conversations whose first message is vague and has no category keywords. The script `src/validate_data.py` checks format, categories, message count, speaker order and duplicate IDs, then merges the files into one dataset.

## Repository structure

```
data/raw/          raw CSV files from data generation (18 files)
data/processed/    merged dataset and model predictions
prompts/           prompts used to generate the data
sql/               exploration queries
src/               Python scripts
dashboard/         Power BI file
docs/              dashboard screenshots
```

## How to run

1. Install PostgreSQL and create an empty database `bank_chats`.
2. `python -m venv .venv`, activate it, then `pip install -r requirements.txt`.
3. Set the database password as an environment variable: `$env:BANK_DB_PASSWORD="..."` (PowerShell).
4. Run in order:
   - `python src/validate_data.py` (validation and merging of files)
   - `python src/load_to_postgres.py` (load into the database)
   - `python src/train_baseline.py` (baseline model, single split)
   - `python src/train_embeddings.py` (embeddings model, single split)
   - `python src/cross_validate.py` (cross-validated comparison of both models)
   - `python src/error_analysis.py` (out-of-fold predictions for all 530 conversations, saved to Postgres and CSV)
   - `python src/show_errors.py` (prints misclassified conversations for manual review)

## Database

The data is loaded into two tables: `conversations` (one row per conversation) and `messages` (one row per message, with a customer/agent role). Exploration queries (window functions, CTEs, JOINs) are in `sql/exploration.sql`.

**Observations from exploration:**
- The set is almost balanced (`karty` has 80 conversations, the rest 90).
- Mixed conversations are spread evenly across category pairs (1-3 conversations per pair).
- The most frequent words in customer messages are mostly polite phrases ("thank you", "I would like"), shared by all categories. Category-specific words show up in some categories (e.g. "transfer", "loan", "complaint"), so the signal exists but is not the only clue.

## Baseline model: TF-IDF + logistic regression

Text is turned into numbers (how often words and word pairs occur, with a lower weight for words that appear in almost every conversation), and a logistic regression is trained on them.

## Embeddings model

Instead of counting words, the multilingual model `paraphrase-multilingual-MiniLM-L12-v2` turns the customer text into a vector of 384 numbers that captures its meaning. I train the same logistic regression on these vectors. The embedding model is pre-trained and never sees the labels from my data.

## Model comparison

**Cross-validation** (5 folds × 3 repeats = 15 runs, identical splits for both models, mean ± standard deviation):

| | TF-IDF | Embeddings |
|---|---|---|
| Accuracy | 0.658 ± 0.034 | 0.714 ± 0.047 |
| Macro F1 | 0.654 ± 0.035 | 0.714 ± 0.046 |
| Single-topic conversations (457) | 69.8% | 75.5% |
| Mixed conversations (73) | 45.2% | 47.9% |

Embeddings gave about 5.6 pp higher accuracy on average and won in 10 of 15 runs. The difference (0.056 ± 0.066) is comparable to the spread of results, so the advantage is probable, not certain. On mixed conversations the models performed similarly.

**Single 80/20 split** (106 test conversations, F1 per category):

| Category | TF-IDF | Embeddings |
|---|---|---|
| `karty` | 0.552 | 0.765 |
| `konto_oplaty` | 0.727 | 0.581 |
| `kredyty_pozyczki` | 0.743 | 0.743 |
| `logowanie_bezpieczenstwo` | 0.769 | 0.714 |
| `przelewy_platnosci` | 0.722 | 0.588 |
| `reklamacje` | 0.600 | 0.556 |
| **Accuracy** | **0.689** | **0.660** |

**Note on evaluation:** on this single split the result is the opposite of the cross-validated one (TF-IDF 68.9%, embeddings 66.0%). It shows how much the result depends on the test sample in such a small dataset, which is why I report cross-validated numbers.

## Error analysis

I analysed the predictions of the embeddings model for all 530 conversations (each one scored by a model that had not seen it, a single 5-fold pass). The model was wrong on 150 conversations (28.3%). Errors are spread out: the most frequent confusion pair is only 9 of 150 cases. Mixed conversations are misclassified twice as often (52.1% vs 24.5%), but they account for only about a quarter of all errors (about 38 of 150).

(The 71.7% accuracy of this single pass differs slightly from the 71.4% cross-validation mean because these are two different procedures.)

I manually read 28 misclassified conversations: the 15 with the highest model confidence and 15 random ones (2 appeared in both groups). The sample is not random, so the counts are indicative.

| Pattern | Description | Example | Count |
|---|---|---|---|
| Overlapping categories | A complaint concerns a topic from another category | `REK_3_14`: appeal against a loan refusal → model: loans | 8 |
| Channel instead of topic | Mentions of the app, phone or password pull the model towards login | `KON_1_12`: phone number change → model: login | 7 |
| Keyword | "Card" or "loan" decides the outcome | `KON_1_22`: card fee → model: cards (confidence 0.99) | 3 |
| Vague or rare topic | The model is unsure (confidence 0.3-0.6) | `KON_2_04`: account matters after a husband's death | 3 |
| Doubtful label | Similar situations carry different labels | `KRE_2_29` and `LOG_1_29` | 3 |
| Unclear | No obvious cause | | 4 |

**Conclusions:**
1. A large part of the errors comes from **overlapping category definitions** that I set myself (e.g. `reklamacje` includes appeals against credit decisions). The model gets a task with fuzzy boundaries, even for a human.
2. Some errors are **inconsistent labels** (two almost identical conversations with different labels). That is why 100% accuracy would not be a realistic goal.
3. The model sees only customer messages, so agent replies such as "Yes" or "Fine" carry no information. This was a deliberate design decision that can be tested in a follow-up experiment.

**What I would improve:** separate request type (complaint, question, fault) from topic (card, loan, transfer), i.e. move to multi-label classification, and manually verify a sample of labels.

## Power BI dashboard

Data comes from Postgres (tables `conversations` and `predictions`). File: `dashboard/bank_classifier.pbix`.

| Page | What it shows |
|---|---|
| Data overview | Number of conversations, mixed conversations, category distribution, average conversation length |
| Comparison of models | Accuracy of both models overall, by category and by conversation type (single or mixed topic) |
| Confusion matrix | Which categories the model confuses with which |
| Model errors | List of misclassified conversations with text, sorted by model confidence |
| Business insights & recommendations | Accuracy by model confidence, key findings and recommendations |

![Data overview](docs/page1.png)
![Comparison of models](docs/page2.png)
![Confusion matrix](docs/page3.png)
![Model errors](docs/page4.png)
![Business insights & recommendations](docs/page5.png)
![](docs/page6.png)

## Business insights & recommendations

**Key findings**
- Embeddings reach 71.4% accuracy (cross-validated, ±4.7 pp) vs 65.8% for TF-IDF (±3.4 pp). The gap is likely real but within the spread of results.
- In a single 5-fold pass, 28.3% of conversations are misclassified (150 of 530). Errors are spread across many category pairs.
- Mixed-topic conversations are misclassified twice as often (52% vs 25%), but about three quarters of all errors still come from single-topic conversations.
- Model confidence is informative:

| Confidence | Conversations | Accuracy |
|---|---|---|
| below 0.5 | 125 | 0.51 |
| 0.5 to 0.7 | 143 | 0.66 |
| 0.7 to 0.9 | 166 | 0.82 |
| 0.9 and above | 96 | 0.90 |

  About 73% of all errors come from the roughly half of conversations with confidence below 0.7 (estimate from rounded values).

**What the errors show** (manual review of 28 misclassified conversations)
- Complaints overlap with several other categories: a complaint about a card payment is both a complaint and a card issue.
- Mentions of the app, phone or password tend to pull conversations towards "login & security" even when the topic is something else.
- Some similar conversations carry different labels, so part of the error is label noise, not model weakness.

**Recommendations**
1. Start with the model suggesting a category to an agent. Overall accuracy of about 7 in 10 is too low for fully automatic routing.
2. Then auto-route only above a confidence threshold of 0.7: this covers about half of conversations (262 of 530) at roughly 85% accuracy. Send the rest to an agent (accuracy there is only about 59%). Even above 0.9 about 1 in 10 is wrong, so keep spot checks. The threshold should be tuned on real data against the cost of a misrouted request.
3. Separate request type (complaint, question, fault) from topic (card, loan, transfer), i.e. move to multi-label classification.
4. Review and relabel inconsistent examples before retraining.
5. Validate on real, anonymised conversations before drawing business conclusions: this dataset is synthetic.

## Limitations

- **Synthetic data.** The conversations were generated by a language model, so they are cleaner and more formulaic than real ones. The results do not transfer directly to real bank data.
- **Small dataset.** 530 conversations, of which only 73 are mixed. Even with cross-validation, results are indicative, and a single test split of 106 conversations moves the score by almost 1 percentage point per conversation.
- **Labels assigned at generation time.** The category of a conversation was set by the prompt, not by manual verification. In mixed conversations, which category "dominates" can be subjective, so part of the model's errors may come from ambiguous labels.
- **One label per conversation.** In reality a request can concern several topics.
- **Error analysis sample.** Based on 28 manually read conversations, half of them chosen by highest model confidence, so the pattern counts are indicative.

## Possible extensions

- Multi-label classification (one conversation can have several topics)
- Comparison with zero-shot classification by a language model
- Manual verification of a sample of labels and an assessment of label quality
- Testing whether including agent messages improves accuracy