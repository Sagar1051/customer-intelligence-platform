# Real-Time Customer Intelligence Platform

Detects emerging customer complaints in e-commerce reviews, tags what they are about, and shows evidence for likely contributors. Built on the public Olist Brazilian e-commerce dataset (about 99k reviews, 2016-2018).

> **Scope note:** "real-time" here means a replay of historical reviews through a streaming-style pipeline. It is not connected to a live data source.

![Dashboard overview](docs/images/01_dashboard_overview.png)

## What it does

1. **Cleans and joins** reviews with order and delivery data.
2. **Scores sentiment** (TF-IDF + logistic regression baseline).
3. **Tags complaint types** for negative reviews (hybrid of keyword rules and a trained classifier).
4. **Detects anomalies** in the 7-day negative-review rate against the previous 8 weeks.
5. **Explains alerts** with late-delivery rates by state and shifts in the complaint mix.
6. **Dashboard** (Streamlit) with date and state filters.

## Key findings

- Late orders (6.7% of delivered) get a negative review **62.4%** of the time, against **9.3%** for on-time orders.
- Monthly negative-review % and late-delivery % correlate at **0.92** (19 months). This is an association, not proof of cause.
- **March 2018** was the clearest alert: the 7-day negative rate reached 29.2% against a 15.4% baseline. Late deliveries into Rio de Janeiro reached 47.8% in the alert window (about 10% in the previous year), and "not received" complaints rose from 44.6% to 57.4% of negative text reviews. In reviews from that month, orders to RJ shipped from São Paulo sellers were late about 49% of the time, against about 1% for RJ sellers, which points at inter-state transport.
- The dataset has no carrier or warehouse records, so these are **suspected contributors, not verified causes**.

![Alert evidence, March 2018](docs/images/02_alert_evidence_march_2018.png)

## Results

### Sentiment (8,085 test reviews, identical texts kept on one side of the split)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.785 | 0.841 | 0.812 |
| Neutral | 0.264 | 0.380 | 0.311 |
| Positive | 0.946 | 0.858 | 0.900 |
| Macro average | | | 0.674 |

Accuracy 0.810. LinearSVC (macro F1 0.653) and Complement Naive Bayes (0.615) did no better.

Neutral is weak partly because star labels are noisy: on a 100-review sample, star-based labels agreed with a reading of the comment text 83% of the time, and only 1 of 9 three-star reviews read as neutral.

### Complaint types (100 unseen negative reviews)

| Method | Accuracy |
|---|---|
| Keyword rules | 52% |
| Trained classifier (cross-validated) | 67% |
| Hybrid (classifier + rule overrides for rare types) | 70% |

The hybrid was chosen after seeing these results, so 70% is optimistic. "Not received" is the most reliable category (F1 about 0.79); rare categories have too few examples to score reliably.

![Complaint categories over time](docs/images/03_complaint_categories.png)

### Anomaly detection

Alert rule: 7-day negative rate more than 3 standard deviations above the mean of the previous 8 weeks, with at least 150 reviews in the window.

| Simulated rise (14 days) | Detected | Median delay |
|---|---|---|
| +5 points | 86% | 4 days |
| +10 points | 100% | 3 days |
| +20 points | 100% | 1 day |

On real data it raised four alert episodes (Nov 2017, Dec 2017, Mar 2018, Aug 2018). Dec 2017 and Mar 2018 match late-delivery peaks. The other two are two days long and unexplained. Alert precision is not measured, because real episodes are not labelled.

### Processing speed (replay of 40,950 reviews, one laptop CPU, SQLite)

| Measure | Result |
|---|---|
| Median latency | 2.84 ms |
| p95 / p99 | 9.16 ms / 16.87 ms |
| Throughput | about 261 reviews/s |
| Valid reviews processed | 40,950 of 40,950 |

Four invalid inputs were logged without stopping the pipeline. One 6.3-minute stall (cause unknown, probably a system pause) is excluded from throughput. Network and message-queue time are not measured.

## Dashboard

State-level view of negative-review and late-delivery rates:

![By state](docs/images/04_state_table.png)

## Run it

```bash
pip install -r requirements.txt
cd dashboard
streamlit run app.py
```

The small aggregated files the dashboard needs are in `dashboard/data/` (no review text), so the dashboard runs without re-running the notebook.

To rebuild everything from the raw data:

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `data/raw/`.
2. Run the cells of `notebooks/01_eda.ipynb` in order. The database-building cells take several minutes.

The notebook was developed interactively and has not been tested end-to-end from a fresh clone.

## Project structure

```
notebooks/    analysis, models, pipeline, anomaly detection
dashboard/    Streamlit app and its data
data/labels/  hand-checked and AI-assisted complaint labels
docs/images/  screenshots
```

## Limitations

- Historical replay on one dataset, in Portuguese, on one machine. No Kafka or load testing.
- Complaint and sentiment labels for the evaluation samples were produced with AI assistance and only partly spot-checked. They are not human ground truth.
- Rare complaint types have very few examples.
- Thresholds were chosen on the same data used to evaluate them.
- Anomaly delay is measured in days, because reviews carry dates but no time of day.
- No transformer model has been tested yet.

## Data and licence

Olist, *Brazilian E-Commerce Public Dataset*, Kaggle, licensed CC BY-NC-SA 4.0. Please credit the source and keep use non-commercial. The raw dataset is not included in this repository.

## Author

Sagar Malgave
