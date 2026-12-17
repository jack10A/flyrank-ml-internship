<div align="center">

# Content Refresh Queue

**A review dashboard for the FlyRank refresh model: which pages to look at first, and why.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.36%2B-FF4B4B?logo=streamlit&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2%2B-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)
![Data](https://img.shields.io/badge/data-30%2C000%20rows%20%C2%B7%20anonymized-2f7dd1)

<img src="screenshots/dashboard.png" alt="Content refresh queue dashboard: metric cards, the ranked queue, and the reason codes behind the first ten items" width="900">

</div>

---

## What this is

The FlyRank internship pipeline scores every piece of content in the bundled dataset for refresh
review, ranks it, and attaches the reason codes behind each call. This dashboard puts that output
on one page so a reviewer can work through the queue without opening a notebook.

It **reads three committed files and nothing else**:

| File | What the page takes from it |
|---|---|
| `data/raw/content_refresh_anonymized.csv` | the 30,000 scored rows, for the trend mix and the dataset totals |
| `outputs/refresh_queue_sample.csv` | the 200-row queue: rank, score, action, confidence, reason codes |
| `outputs/model_report.md` | the model comparison table and the feature importances |

Nothing is retrained, re-scored or fetched. What the page shows is the pipeline's own output,
read back.

## The page

- **Four headline numbers** - rows scored, size of the committed queue, share of the data that is
  declining, and the best model's precision@50.
- **Filters** - by action, by confidence, and by a minimum 90-day impressions floor. The filters
  hide rows; the order is always `final_rank`.
- **The queue** - rank, content id, score, suggested action, confidence, impressions, sessions and
  trend, for every row the filters leave visible.
- **Why the first ten are queued** - the reason codes for ranks 1 to 10, with the two codes that
  sit on all 200 rows stripped out, since those order the queue but separate nothing.
- **Reason code frequency** - how often each code fires among the rows currently shown, as a count
  and a share.
- **Feature importance** - what the random forest leans on, straight from the report.
- **Trend mix and action mix** - the label distribution over all 30,000 rows, next to the actions
  the committed queue actually asks for.
- **How the model was chosen** - the four-way comparison from the report, with the split noted.

<div align="center">
<img src="screenshots/reasons-and-model.png" alt="Reason code frequency, feature importance, trend mix, action mix and the model comparison table" width="900">
</div>

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens on `http://localhost:8602` (the port is set in `.streamlit/config.toml`). It needs the two files under `outputs/` and the CSV
under `data/raw/` to be present; it will stop with a clear message if they are missing.

## The numbers, as the dashboard reads them

| | |
|---|---|
| Rows scored | 30,000 |
| Declining rows in the data | 16,262 (54.2%) |
| Trend mix | down 16,262 / stable 5,962 / up 4,388 / new 2,236 / flat 1,152 |
| Committed queue | 200 rows, scores 76.8 - 81.6 |
| Queue actions | 130 refresh + review CTR / 35 refresh / 35 refresh + review engagement |
| Queue confidence | 161 high / 39 medium |
| Best model | `random_forest` on `client_holdout` |
| random forest | ROC AUC 0.750, avg precision 0.618, precision@50 0.740, recall 0.744, F1 0.640 |
| baseline rules | ROC AUC 0.627, avg precision 0.468, precision@50 0.240 |
| Top features | `days_with_impressions` 0.158, `log_impressions_90d` 0.128, `avg_position` 0.109, `content_age_days` 0.096 |

The full scored queue in the pipeline run was 30,000 rows: 13,093 `monitor`, 8,178 `refresh`,
6,657 `refresh_and_review_ctr`, 1,990 `refresh_and_review_engagement`, 82 `expand_and_refresh`.

## What the data will not support

Worth reading before anyone acts on a row in this queue.

- **The items are anonymous.** `content_id` and `client_id` are opaque, and the dataset carries no
  titles, URLs, domains, client names or keywords - the model never sees them either. A row tells
  you *that* something is worth reviewing, never *what* it is.
- **Only 200 of 30,000 scored rows are committed.** The queue file is a sample of the pipeline's
  output, so every count and share on the right-hand side of the page describes those 200 rows.
  The trend mix is the one panel drawn from the full 30,000.
- **The label is a trailing observation.** `is_declining_label` is derived from `trend_direction`,
  which describes the past. The model learns to recognise pages that already look like they are
  declining; it does not forecast a future outcome.
- **The score is a ranking, not a probability.** `final_refresh_score` spans 76.8 to 81.6 across
  the sample. The neighbouring numbers are close together on purpose: they order the queue, and a
  gap of 0.3 is not a meaningful difference in quality. The model's own probability is a separate
  column in the report.
- **Precision@50 of 0.740 means the top of the queue is about three-quarters right.** In the
  held-out clients, roughly 37 of the top 50 really were declining. Expect false positives.
- **The queue is nearly all declining by construction.** 197 of the 200 rows carry a `down` trend,
  because the queue is the top slice. The sample cannot tell you how the model behaves in the
  middle of the distribution.
- **One split, one seed, three models.** Validation is a single `client_holdout` split, not a
  time-based one, so it says how the model generalises to unseen clients, not to next quarter.
- **No causal claim.** There is no experiment in this data. A high score says a page looks like
  the declining pages the model was trained on. It does not say a refresh will fix it.
- **30,000 rows is a slice.** The program's full release is far larger. Rates here need not hold
  at that scale.
- **The reason codes are pipeline rules, not model explanations.** They are flags the pipeline
  attaches alongside the score. The dashboard shows them as labels, not as per-item attributions.

## Files

```
app.py                          the dashboard
.streamlit/config.toml          light theme, port, headless
requirements.txt                pandas, numpy, scikit-learn, matplotlib, streamlit
data/raw/content_refresh_anonymized.csv   30,000 anonymized rows, 44 columns
outputs/refresh_queue_sample.csv          200-row queue
outputs/model_report.md                   model comparison, features, queue preview
screenshots/                    the two images above
SETUP.md, GUIDE.md              the internship program's own setup and file guide
docs/internship-starter-readme.md         the starter README this page replaced
```

## Data use

The dataset is the anonymized slice provided with the internship and stays under the program's
data-use terms (`DATA_USE.md`). Nothing in this repo identifies a client, a page or a person.
