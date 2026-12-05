# Architecture

This document explains how the GitHub Issue Auto-Labeler & Duplicate Finder is built: its
parts, how data moves between them, and why it is designed this way. For results, see
[`outputs/M4_EVALUATION.md`](../outputs/M4_EVALUATION.md). For setup, see the
[README](../README.md) and [`DEPLOYMENT.md`](DEPLOYMENT.md).

---

## 1. The big picture

The system has two halves that share one prediction core:

- **Offline pipeline** (scripts, run occasionally): collects issues from GitHub, prepares the
  data, trains and evaluates the models, and saves a **model bundle**.
- **Online service** (FastAPI app, always running): loads the bundle and answers new issues,
  from the web page, the API, or GitHub webhooks.

```mermaid
flowchart LR
    subgraph Offline["Offline pipeline (scripts/)"]
        A[Collect issues<br/>GitHub REST + GraphQL] --> B[Prepare<br/>clean, map labels, split]
        B --> C[Train<br/>classifier + search index]
        C --> D[Evaluate<br/>test set, unseen repos,<br/>real duplicates]
    end
    C --> M[(Model bundle<br/>models/)]
    subgraph Online["Online service (src/issue_triage/service/)"]
        M --> P[Prediction core<br/>predictor.py]
        W[Web page + API] --> P
        H[GitHub webhook] --> P
        P <--> S[(SQLite<br/>data/triage.db)]
    end
    G((GitHub)) -- issue events --> H
    P -- suggestion comment --> G
```

**System context:** who talks to whom when the bot is live.

```mermaid
flowchart LR
    U[Issue author] -- opens issue --> GH((GitHub))
    GH -- "signed webhook (issues event)" --> NG[ngrok tunnel]
    NG --> APP[FastAPI app<br/>localhost:8000]
    APP -- "REST API (token)" --> GH
    APP --- DB[(SQLite)]
    APP --- MB[(Model bundle)]
    MT[Maintainer] -- "web page (local only for DB)" --> APP
    GH -- bot comment --> MT
```

---

## 2. Offline pipeline

Every step is a script that can be re-run, and every data snapshot carries a checksum manifest.

```mermaid
flowchart TD
    R1[collect_github.py<br/>search / issues / labeled modes] --> RAW[(data/raw/*/<br/>JSONL + collection_manifest.json)]
    R2[collect_duplicate_pairs.py<br/>GraphQL duplicateOf] --> PAIRS[(duplicate_pairs.csv)]
    R3[collect_canonical_issues.py<br/>originals of duplicates] --> RAW
    RAW --> V[verify_manifest.py<br/>SHA-256 + row counts]
    RAW --> PREP[prepare_dataset.py<br/>merge, dedupe, clean,<br/>map labels, per-repo time split]
    PREP --> CSV[(data/processed/<br/>issues_clean.csv<br/>classification_model.csv)]
    CSV --> R2
    CSV --> TRAIN[train_models.py]
    TRAIN --> BUNDLE[(models/)]
    TRAIN --> LOG[(experiments/experiment_log.jsonl)]
    BUNDLE --> EVAL[evaluate_models.py<br/>evaluate_retrieval.py<br/>compare_*.py]
    PAIRS --> EVAL
    EVAL --> OUT[(outputs/ reports + JSON)]
```

| Step | Script | Key output |
| --- | --- | --- |
| Collect | `collect_github.py` | Raw issue snapshots (JSONL) + manifest with query, time, rate-limit state, SHA-256 |
| Duplicate truth | `collect_duplicate_pairs.py` | Pairs from GitHub's structured `duplicateOf` field (never from text similarity) |
| Complete the pairs | `collect_canonical_issues.py` | Original issues that the collection missed |
| Prepare | `prepare_dataset.py` | Cleaned table, Bug/Feature/Docs target, chronological split per repository |
| Train | `train_models.py` | Model bundle; every run logged with data hash and git commit |
| Evaluate | `evaluate_models.py`, `evaluate_retrieval.py`, `compare_label_strategies.py`, `compare_domain_coverage.py` | Metrics, error lists, threshold tables in `outputs/` |

**Leakage rules built into the pipeline**

- Model input is only what exists when an issue is opened: title + body. Comments, final
  labels, closing reasons and `duplicateOf` are never features.
- Splits are by time **within each repository**: oldest 70% train, next 15% validation,
  newest 15% test.
- Model choice and thresholds are decided on validation data; the test split is only reported.

### The model bundle (`models/`)

| File | Contents |
| --- | --- |
| `classifier.joblib` | The trained label classifier |
| `index_records.json` | The searchable issues (repo, number, title, cleaned text, label) |
| `index_embeddings.npy` | Pre-computed MiniLM vectors for those issues |
| `model_card.json` | Which model, its settings, how it was selected, validation scores, data hash, config |

The bundle is not in Git; `train_models.py` rebuilds it.

---

## 3. The prediction core (`predictor.py`)

One function, `TriagePredictor.predict()`, serves the web page, the API and the webhook,
so every entry point behaves the same.

```mermaid
flowchart TD
    IN[title + body<br/>+ repository, created_at] --> CLEAN[clean_issue_text<br/>keep code & errors,<br/>mask URLs and @users]
    CLEAN --> SCOPE{repository known?}
    SCOPE -- yes --> RIDX[that repository's issues only]
    SCOPE -- no --> AIDX[all collected issues]
    CLEAN --> CLS[General classifier<br/>P Bug / Feature / Docs]
    RIDX --> ADAPT[Repo adaptation<br/>vote of similar issues<br/>the maintainers labelled]
    CLS --> ADAPT
    ADAPT --> GATE{confidence ≥ 0.70<br/>and ≥ 8 words?}
    GATE -- yes --> L1[suggest_label]
    GATE -- no --> L2[needs_manual_review]
    RIDX --> SRCH[Hybrid search<br/>older issues only,<br/>never itself]
    AIDX --> SRCH
    SRCH --> DEC{top similarity}
    DEC -- "≥ 0.70" --> D1[possible_duplicate]
    DEC -- "≥ 0.55" --> D2[check_similar]
    DEC -- lower --> D3[no_strong_match<br/>closest issues still shown]
```

### Labelling

- **Model:** TF-IDF on word 1–2-grams and character 3–5-grams, then logistic regression.
  The character grams catch identifiers like `KeyError` and typos.
- **Repo-balanced training:** every (repository, label) group carries equal total weight, so
  one repository's labelling habits cannot dominate.
- **Repo adaptation:** the search also returns up to 10 similar *earlier* issues from the same
  repository. Those with a maintainer label and similarity ≥ 0.45 vote, weighted by similarity:

  `final = (1 − w) · general + w · vote`, where `w = 0.6 · min(1, n / 3)` and `n` = the
  number of voting issues.

  A brand-new repository has no labelled issues, so the general model is used unchanged.

### Duplicate search (`retrieval.py`)

- **Hybrid score:** `0.6 × cosine(MiniLM embeddings) + 0.4 × cosine(TF-IDF)`. Meaning-based
  matching finds reworded duplicates; word matching keeps exact error messages.
- **Same repository only** whenever the repository is known. 164 of 173 verified duplicates
  point to an issue in the same repository.
- **Past only:** candidates must be created before the new issue, and the issue never
  matches itself.
- `RetrievalIndex.for_repository()` builds a small index for one repository from the stored
  issues. It reuses existing embeddings and encodes only new ones.

### Decisions and thresholds

All thresholds live in [`config/model_config.json`](../config/model_config.json) and are
re-read at start-up, so they can change without retraining.

| Output | Rule | Default |
| --- | --- | --- |
| Suggested label | confidence ≥ `min_confidence` and text ≥ `min_words` | 0.70, 8 words |
| `possible_duplicate` | top similarity ≥ `duplicate_threshold` | 0.70 |
| `check_similar` | ≥ `review_threshold`, or a short issue ≥ `short_issue_review_floor` | 0.55 / 0.50 |
| `no_strong_match` | otherwise; the closest issues are still listed | — |

The system never says "not a duplicate". M4 showed that a similarity score alone cannot
prove or rule out a duplicate, so the useful output is the ranked list for a human to check.

---

## 4. Online service (`src/issue_triage/service/`)

```mermaid
flowchart LR
    subgraph API["FastAPI app (app.py)"]
        R1["GET / (web page)"]
        R2["POST /predict<br/>POST /analyze/issue-url<br/>POST /analyze/repo-url"]
        R3["POST /webhook/github"]
        R4["/db/... (local only)"]
        R5["GET /health /metrics /events"]
    end
    R3 --> Q[[Ordered job queue<br/>one worker thread]]
    Q --> TS[TriageService]
    R2 --> TS
    R4 --> ST
    TS --> PR[TriagePredictor]
    TS --> GC[GitHubClient<br/>github_api.py]
    TS --> ST[(IssueStore<br/>storage.py / SQLite)]
    TS --> MO[Metrics<br/>monitoring.py]
    R5 --> MO
    GC <--> GH((GitHub API))
    SE[Settings<br/>.env] -.-> TS
```

| Module | Responsibility |
| --- | --- |
| `app.py` | Routes, request validation, `TriageService` (prediction, repository sync, bot actions), ordered worker queue, optional poller |
| `github_api.py` | GitHub REST client: rate-limit tracking, ETag cache, retries with backoff, timeouts, clear errors (429 / 404 / 410) |
| `storage.py` | SQLite `IssueStore`: repositories and issues, full issue JSON, the bot's last suggestion |
| `webhook.py` | HMAC-SHA256 signature check, redelivery dedupe, bot comment text |
| `monitoring.py` | Request counts, latency p50/p95, decision counts, manual-review rate, live feed |
| `settings.py` | Reads `.env`; safe defaults; never exposes secrets |
| `static/index.html` | The web page: five tabs (issue link, typed issue, repo scan, live feed, database) |

### Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Web page |
| POST | `/predict` | Label + similar issues for a typed title/body |
| POST | `/analyze/issue-url` | Same, for any public GitHub issue link |
| POST | `/analyze/repo-url` | Label a repository's newest issues (one API call) |
| POST | `/webhook/github` | GitHub `issues` events (opened, edited, labeled, unlabeled, closed, reopened, deleted) |
| GET | `/health`, `/metrics`, `/events` | Status, numbers, live feed |
| GET/POST/DELETE | `/db/repos[...]` | Manage stored repositories and issues (local only) |

### What happens when an issue is opened

```mermaid
sequenceDiagram
    participant U as Issue author
    participant GH as GitHub
    participant API as FastAPI /webhook/github
    participant Q as Job queue (1 worker)
    participant S as TriageService
    participant DB as SQLite
    participant P as Predictor

    U->>GH: opens issue #13
    GH->>API: POST issues/opened (signed)
    API->>API: verify signature, skip repeated delivery ID
    API-->>GH: 202 Accepted (within milliseconds)
    API->>Q: queue job
    Q->>S: process #13
    alt repository seen for the first time
        S->>GH: list newest 100 issues (1 call)
        S->>DB: store them
    end
    S->>DB: read this repository's issues
    S->>P: predict(title, body, created_at, same-repo index)
    P-->>S: label + similar issues + decisions
    S->>DB: store #13 with the suggestion
    opt repo in BOT_REPOSITORIES and comments enabled
        S->>GH: already commented? (check hidden marker)
        S->>GH: post suggestion comment
    end
```

Why the queue: two issues opened seconds apart must be handled in order. Otherwise #14 could
be searched before #13 was stored, and the repeat would be missed. A regression test sends two
webhooks back to back to check this.

### Pasting an issue link

```mermaid
sequenceDiagram
    participant B as Browser
    participant API as FastAPI
    participant GH as GitHub
    participant DB as SQLite
    participant P as Predictor
    B->>API: POST /analyze/issue-url
    API->>GH: GET the issue (1 call)
    API->>DB: repository's stored issues (fetch 100 from GitHub if new)
    API->>P: predict with the issue's own created_at
    P-->>API: result
    API->>DB: store issue + suggestion
    API-->>B: every step: cleaned text, probabilities, similar issues, decision, maintainers' real label
```

---

## 5. Data model

### SQLite (`data/triage.db`)

```mermaid
erDiagram
    REPOSITORIES ||--o{ ISSUES : "has (deleted together)"
    REPOSITORIES {
        int id PK
        text full_name UK "owner/repo, case-insensitive"
        text owner
        text name
        text source "manual / github / webhook"
        text added_at
        text last_synced_at "last full fetch from GitHub"
    }
    ISSUES {
        int id PK
        int repository_id FK
        int number "unique per repository"
        text title
        text body
        text labels "JSON array"
        text state
        text url
        text created_at
        text source "github / webhook / manual"
        text data "full issue as JSON"
        text prediction "bot's last suggestion as JSON"
        text stored_at
    }
```

- The database is the bot's **memory** for duplicate search. Deleting an issue there removes it
  from future comparisons; adding one by hand includes it.
- Webhook events keep it current (opened → insert with suggestion; edited / labeled / closed
  → update; deleted → remove).
- A plain GitHub sync never overwrites how an issue first arrived, or its stored suggestion.

### Raw snapshots (`data/raw/<snapshot>/`)

Each line is `{"repository", "collected_at", "source_endpoint", "issue": <GitHub issue JSON>}`.
`collection_manifest.json` records the query, time, rate-limit state, row count and SHA-256
of every file. Only the manifests are committed; the snapshots contain GitHub usernames.

---

## 6. Security and safety

| Concern | How it is handled |
| --- | --- |
| Fake webhook calls | Every delivery must carry a valid `X-Hub-Signature-256` (HMAC with the shared secret); without a configured secret, all deliveries are refused |
| Repeated deliveries | Delivery IDs are remembered; repeats are ignored, so the bot never comments twice |
| Bot writing where it shouldn't | It only writes to repositories in `BOT_REPOSITORIES`, and comments are off unless `BOT_POST_COMMENTS=true` |
| Wrong automatic actions | Suggest-only by default: labels are never applied unless `BOT_APPLY_LABELS=true`; issues are never closed or edited |
| Public exposure through ngrok | `/db` endpoints refuse any request carrying `X-Forwarded-For` or not from localhost (403) |
| Secrets | Token and webhook secret live only in `.env` (Git-ignored); `/health` shows only *whether* they are set |
| Token scope | Fine-grained token: public read + *Issues: write* on the bot's repositories only |
| Privacy | Raw snapshots and the database stay local; the live feed keeps titles and decisions, not bodies or authors |

## 7. Reliability

| Situation | Behaviour |
| --- | --- |
| GitHub needs a reply within 10 s | Webhook replies `202` at once; work happens in the queue |
| GitHub rate limit reached | Clear `429` with the reset time; short `retry-after` waits are retried once, long ones are not |
| GitHub slow or failing | 10 s timeouts, up to 2 retries with exponential backoff, then a clear error |
| Unchanged GitHub data | ETag sent; a `304 Not Modified` reuses the cached copy |
| Embedding model can't load | Search falls back to TF-IDF; the app keeps running |
| Model bundle missing | App starts in a degraded state; `/health` says what to run |
| One bad event | Logged and counted in `/metrics`; the worker continues with the next |
| Bot comment refused (e.g. 403) | Counted as `github_write` error; the issue itself is unaffected |

**Concurrency:** one worker thread processes issue events in order; a lock protects the
search index while web requests read it; SQLite uses one shared connection, and every write
goes through a lock.

---

## 8. Code map

```
src/issue_triage/
├── preparation.py      text cleaning, label taxonomy mapping, splits, quality summary
├── github_client.py    collection client + snapshot/manifest writers (standard library only)
├── datasets.py         load prepared CSVs into training splits and search records
├── classification.py   majority, TF-IDF, embedding and ensemble classifiers; repo-balanced weights
├── embeddings.py       MiniLM sentence encoder (loaded lazily)
├── retrieval.py        IssueRecord, TF-IDF / BM25 / embedding / hybrid search, per-repo index
├── metrics.py          Macro-F1, per-class scores, confusion matrix, Recall@K, MRR
├── predictor.py        the prediction core; model bundle save/load
└── service/            the online app (section 4)
```

## 9. Key design decisions

| Decision | Reason | Evidence |
| --- | --- | --- |
| Bug / Feature / Documentation only | "Question" failed the data rule: 52% of examples from one repository | M4 A1 |
| Per-repository time split | Predict the future from the past; keep every repository in the test set | M4 A1 |
| Simple TF-IDF model | With enough data it beat embeddings and the ensemble, and it is fast and explainable | M4 A2 |
| Repo-balanced training | Removed one repository's labelling bias; test Macro-F1 0.799 → 0.838 | M4 A7–A8 |
| Web-app repositories added | Fixed login bugs being called "Feature" | M4 A8 |
| Same-repository duplicate search | 95% of verified duplicates are in the same repository | M4 A7 |
| Ranked list over yes/no | Similarity can't prove a duplicate; Recall@5 0.737 is the useful signal | M4 A6 |
| SQLite as the bot's memory | Survives restarts; maintainers can add or remove what the bot compares against | M5 |

Evidence references point to sections of
[`outputs/M4_EVALUATION.md`](../outputs/M4_EVALUATION.md) and
[`outputs/M5_PROTOTYPE.md`](../outputs/M5_PROTOTYPE.md).

## 10. Extending the system

- **Watch another repository:** add a webhook on it and list it in `BOT_REPOSITORIES` (see
  [`DEPLOYMENT.md`](DEPLOYMENT.md)). No retraining is needed.
- **Add training repositories:** add them to `config/repositories.json` and their labels to
  `config/label_taxonomy.json`, collect, then re-run prepare → train → evaluate.
- **Swap the classifier:** implement `fit(texts, labels, groups)` and `predict_proba(texts)`
  in `classification.py`; the predictor and the app don't change.
- **Change behaviour without retraining:** edit the thresholds in
  `config/model_config.json` and restart the app.
