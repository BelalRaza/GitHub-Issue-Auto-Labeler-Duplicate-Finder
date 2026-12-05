# GitHub Issue Auto-Labeler & Duplicate Finder

> An NLP triage assistant for GitHub repositories. When a new issue is opened, it **suggests
> a label** (Bug / Feature / Documentation) and **finds earlier issues in the same repository
> that look like the same problem**. Then it leaves a comment for the maintainers.

It **suggests, it never decides**. Low-confidence cases are marked "needs a human", and the bot
never closes, edits or labels an issue by itself.

```
New issue opened ──► GitHub webhook ──► clean the text ──┬──► classifier ──────────► "Bug, 92% sure"
                                                         └──► same-repo search ────► "might be the same as #12"
                                                                                       │
                                                         bot comment on the issue ◄────┘
```

---

## Results

Measured on real GitHub data. Every split and threshold is chosen without looking at the test
set. Full details are in [`outputs/M4_EVALUATION.md`](outputs/M4_EVALUATION.md).

| What | Result | Target |
| --- | --- | --- |
| Label accuracy on 1,894 unseen *future* issues (16 repos) | **Macro-F1 0.831**, accuracy 90.0% | Macro-F1 ≥ 0.75 ✅ |
| Labelling a repository the model has **never seen** | Macro-F1 0.704 (leave-one-repo-out) | reported as a limitation |
| At the 70% confidence gate | 87% of issues get a label, **94% of those are correct** | — |
| Finding the original of a **real** duplicate (156 GitHub-verified pairs, same repository) | Recall@5 **0.737**, Recall@10 0.795 | Recall@5 ≥ 0.80, just missed |
| Webhook response time | well under 1 s (GitHub requires < 10 s) | ✅ |

Per class on the test set: Bug F1 0.94 · Feature F1 0.79 · Documentation F1 0.76.

---

## How it works

```mermaid
flowchart LR
    A[New issue<br/>title + body] --> B[Clean text<br/>keep code & errors,<br/>mask URLs and @users]
    B --> C[TF-IDF word + character<br/>n-grams → logistic regression<br/>repo-balanced training]
    B --> D[Hybrid search<br/>MiniLM embeddings + TF-IDF]
    E[(SQLite: this repo's<br/>earlier issues)] --> D
    E -. maintainers' labels .-> C
    C --> F{confidence ≥ 0.70?}
    F -->|yes| G[Suggested label]
    F -->|no| H[Needs a human]
    D --> I[Top 5 similar issues<br/>+ possible duplicate / check / no strong match]
```

- **Two tasks, evaluated separately.** Classification is scored with Macro-F1, so the large Bug
  class can't hide poor Feature/Docs results. Duplicate search is scored with Recall@K against
  GitHub's own `duplicateOf` links, never against text similarity alone.
- **Same-repository duplicate search.** 164 of 173 verified duplicates point to an issue in
  the same repository, so a new issue is only compared with its own repo's earlier issues.
- **Learns each repository's conventions.** When maintainers have labelled similar earlier
  issues, those labels are blended into the prediction.
- **No future information.** Only issues created *before* the new one are searched, and
  comments, final labels and closing reasons are never model inputs.

Full architecture, with component, sequence and data-model diagrams:
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Quick start

### 1. Install (Python 3.13)

```bash
python3.13 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

### 2. Get data and train a model

Collected issues are **not** in Git (they contain GitHub usernames). The repository holds a
checksum manifest for every snapshot instead. The fastest route is the 1,000-issue pilot (no
token needed, one Search API call per repository):

```bash
python3 scripts/collect_github.py --mode search --repositories config/repositories.json --output data/raw/pilot
```

```bash
.venv/bin/python scripts/prepare_dataset.py --input data/raw/pilot --taxonomy config/label_taxonomy.json --split-scope repository --output data/processed
```

```bash
.venv/bin/python scripts/train_models.py --choose tfidf_repo_balanced
```

For the full 16-repository model, see [Reproduce the full results](#reproduce-the-full-results).

### 3. Run the app

```bash
.venv/bin/uvicorn issue_triage.service.app:app --app-dir src --port 8000
```

Open **http://localhost:8000**:

| Tab | What it does |
| --- | --- |
| **Paste an issue link** | Analyse any public GitHub issue and see every step: cleaned text, label probabilities, similar issues, decision |
| **Type an issue** | Same, offline, for text you type |
| **Scan a repo** | Label a repository's newest issues in one API call and compare with the maintainers' labels |
| **Live bot feed** | Issues arriving through the webhook, with latency and decision counts |
| **Database** | Add or delete repositories and issues stored in SQLite (works only from this computer) |

API docs: http://localhost:8000/docs · health: `/health` · metrics: `/metrics`.

### 4. Connect a repository (live bot)

Copy `.env.example` to `.env`, add a GitHub token and a webhook secret, expose the app with
ngrok, and add a webhook to your repository. Step-by-step:
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) and [`docs/GITHUB_TOKEN_SETUP.md`](docs/GITHUB_TOKEN_SETUP.md).

---

## Configuration

All settings live in `.env`, which Git ignores. See `.env.example`.

| Variable | Purpose | Default |
| --- | --- | --- |
| `GITHUB_TOKEN` | Raises GitHub's limit from 60 to 5,000 requests/hour; needs *Issues: write* to comment | none |
| `GITHUB_WEBHOOK_SECRET` | Every webhook delivery must be signed with it | none: webhooks refused |
| `BOT_REPOSITORIES` | Repositories the bot may comment on (`owner/repo`, comma-separated) | none |
| `BOT_POST_COMMENTS` | Post a suggestion comment on new issues | `false` |
| `BOT_APPLY_LABELS` | Apply the suggested label automatically | `false` |
| `POLL_REPOSITORIES` | Watch repositories without a webhook (checked once a minute) | none |
| `TRIAGE_DB` | Location of the SQLite issue database | `data/triage.db` |

Model thresholds (label confidence, duplicate cut-offs) are in
[`config/model_config.json`](config/model_config.json) and can be changed without retraining.

---

## Reproduce the full results

Needs a GitHub token (about 500 API calls in total). Each command writes a checksummed snapshot
next to its manifest.

```bash
python3 scripts/collect_github.py --mode labeled --repositories config/repositories.json --taxonomy config/label_taxonomy.json --output data/raw/labeled --max-pages 5
```

```bash
python3 scripts/collect_github.py --mode issues --repositories config/repositories.json --output data/raw/full --max-pages 20
```

```bash
python3 scripts/collect_github.py --mode labeled --repositories config/repositories_webapps.json --taxonomy config/label_taxonomy.json --output data/raw/labeled_webapps --max-pages 3
```

```bash
python3 scripts/collect_github.py --mode issues --repositories config/repositories_webapps.json --output data/raw/full_webapps --max-pages 5
```

Then merge, resolve the verified duplicate pairs, add their original issues, and rebuild:

```bash
.venv/bin/python scripts/prepare_dataset.py --input data/raw/pilot data/raw/labeled data/raw/full data/raw/labeled_webapps data/raw/full_webapps --taxonomy config/label_taxonomy.json --split-scope repository --output data/processed
```

```bash
python3 scripts/collect_duplicate_pairs.py --issues data/processed/issues_clean.csv --output data/processed/duplicate_pairs.csv
```

```bash
python3 scripts/collect_canonical_issues.py
```

```bash
.venv/bin/python scripts/prepare_dataset.py --input data/raw/pilot data/raw/labeled data/raw/full data/raw/canonical data/raw/labeled_webapps data/raw/full_webapps --taxonomy config/label_taxonomy.json --split-scope repository --output data/processed
```

Train and evaluate:

```bash
.venv/bin/python scripts/train_models.py --choose tfidf_repo_balanced
```

```bash
.venv/bin/python scripts/evaluate_models.py --out outputs/m4_webapps
```

```bash
.venv/bin/python scripts/evaluate_retrieval.py --pairs data/processed/duplicate_pairs.csv --scope same_repository --out outputs/m4_full/retrieval_pairs_same_repo.json
```

Check a snapshot against its committed checksums:

```bash
python3 scripts/verify_manifest.py data/raw/pilot/collection_manifest.json
```

GitHub keeps receiving new issues, so a fresh collection gives slightly different numbers from
the reports. The manifests record exactly which snapshot each result came from.

---

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

49 tests cover text cleaning, label mapping, leakage-sensitive splits, the models, duplicate
search, the SQLite store, and the API. The API tests run against a fake GitHub, covering webhook
signatures, redelivery, rate limits, the ordered queue, and the bot's write permissions. The
data-preparation tests need only the standard library.

---

## Project structure

```
config/                 repositories, label taxonomy, model thresholds
scripts/                collection, preparation, training, evaluation, experiments
src/issue_triage/       cleaning, classifiers, retrieval, prediction core
src/issue_triage/service/
    app.py              FastAPI app: web page, API, webhook, ordered worker queue
    github_api.py       rate-limit aware GitHub client (ETag cache, retries, timeouts)
    storage.py          SQLite store: repositories + issues (JSON) + bot suggestions
    webhook.py          signature check, redelivery dedupe, comment text
    static/index.html   the web page
data/raw/*/             collection manifests (snapshots themselves are not committed)
outputs/                milestone reports and machine-readable results
experiments/            one log line per training/evaluation run
docs/                   project plan, deployment and token guides, M1–M2 handbook
tests/                  49 unit and API tests
```

---

## Design decisions worth knowing

| Decision | Why |
| --- | --- |
| Three classes, not four | "Question" failed the data rule: 52% of examples came from one repository, which would teach the model that repo's style |
| Time-based splits *per repository* | The model must predict future issues from past ones; a random split would leak later vocabulary into training |
| Repo-balanced training | Without it, one repository's label habits (VS Code: mostly Feature) leaked into every prediction. Fixing it raised test Macro-F1 from 0.799 to 0.838 |
| Six web-app repositories added | The live demo showed login bugs labelled "Feature", because the first ten repositories were all developer tools |
| Duplicate cut-off is not a verdict | Real duplicates score only slightly higher than ordinary look-alikes, so the ranked list matters more than any yes/no |
| Database pages are local-only | ngrok makes the app public; requests that arrive through the tunnel are refused (HTTP 403) |

## Limitations

- Repositories the model has never seen are harder (Macro-F1 0.70 vs 0.83), especially if
  they label things unusually.
- Web-app documentation issues are rare in the training data (14 examples).
- English only.
- Similarity scores can't prove a duplicate. A maintainer always makes the final call.

---

## Milestones

| Milestone | Status | Evidence |
| --- | --- | --- |
| M1 Problem definition | ✅ | [`docs/m1_m2/M1_M2_PROJECT_HANDBOOK.md`](docs/m1_m2/M1_M2_PROJECT_HANDBOOK.md) |
| M2 Data preparation | ✅ 16,302 issues, 16 repositories, 173 verified duplicate pairs | [`outputs/M2_EDA_REPORT_FULL.md`](outputs/M2_EDA_REPORT_FULL.md) |
| M3 Models | ✅ baselines, embeddings, ensemble, hybrid retrieval | [`outputs/M3_RESULTS.md`](outputs/M3_RESULTS.md) |
| M4 Evaluation | ✅ test set, error analysis, robustness, unseen repositories, real duplicates | [`outputs/M4_EVALUATION.md`](outputs/M4_EVALUATION.md) |
| M5 Deployment | ✅ FastAPI app, GitHub webhook bot, SQLite store, monitoring | [`outputs/M5_PROTOTYPE.md`](outputs/M5_PROTOTYPE.md) |
| M6 Final delivery | 🚧 in progress | [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) |

New to the project? Read [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) first. It explains the
problem, the demo and the GitHub rate limits in plain language.
