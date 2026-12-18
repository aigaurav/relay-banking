# Relay · Banking support ticket routing

[**Try the live demo**](https://aigaurav.github.io/relay-banking/) · [How it works](#routing-policy-and-evaluation) · [Run locally](#try-the-demo)

Relay classifies banking questions into 77 intents, automatically assigns clear requests and lets a reviewer resolve uncertain or off-topic ones. It combines a fine-tuned MiniLM model, FastAPI, SQLite, an interactive dashboard and reproducible evaluation.

**87.21% of held-out banking tickets were routed automatically. Of those, 97.62% were correct.** The broader 77-class model scored 0.9275 macro F1 on all test messages.

[Interactive error analysis](reports/comparison.html) · [Deployment guide](DEPLOYMENT.md)

## Browser demo

Open the [GitHub Pages demo](https://aigaurav.github.io/relay-banking/) and enter a synthetic banking question. The first request downloads the model and runtime (about 36 MB). Inference uses ONNX Runtime Web in your browser. Messages never go to a prediction server. The queue and metrics live in tab memory and clear on reload.

| Edition | Macro F1 | Auto-routed | Accuracy on routed tickets | Off-topic review |
| --- | ---: | ---: | ---: | ---: |
| Browser · INT8 ONNX | 91.64% | 85.58% | 97.23% | 97.80% |
| FastAPI · PyTorch | 92.75% | 87.21% | 97.62% | 97.90% |

The [ONNX audit](docs/audit.json) uses the exported model, the original tokenizer and one example per inference. The browser uses a compact English WordPiece tokenizer. Unicode handling and runtime rounding can differ. The browser explains predictions by removing one word at a time. The full Python app uses a LIME-style surrogate and persists the review queue. The remaining results below describe the Python app.

## Try the demo

Run `make run` from the prepared project, then open [the dashboard](http://127.0.0.1:8787) or [the API docs](http://127.0.0.1:8787/docs). For a fresh checkout run `make install` and `make all` first using Python 3.11. Use synthetic messages only.

1. Route “My card payment was declined” and inspect the top three scores. Choose **Explain prediction** to see which words contributed most.
2. Try **Off topic**. Open **Review queue**, select **Out of scope** and resolve the ticket. Check the resolved tab for the final outcome.
3. Open **Monitoring** to see recent traffic, review share, p95 latency and predicted intent mix. Use **Refresh** to update the window.
4. Open **Model report** to compare both classifiers on the same messages. This offline report covers all predictions before applying the routing policy.

```mermaid
flowchart LR
    A[Message] --> B[FastAPI]
    B --> C[MiniLM encoder]
    C --> D{Length, similarity and confidence}
    D -->|Pass| E[Assign intent]
    D -->|Review| F[Human decision]
    E --> G[(SQLite)]
    F --> G
    G --> H[Latency and drift monitoring]
```

## Routing policy and evaluation

The classifier uses temperature scaling fitted by minimizing validation negative log likelihood. At T=0.9872 validation loss moved only from 0.27083 to 0.27079. The same validation split selected the checkpoint and policy, so these fitting statistics are descriptive. Evaluation uses separate test data.

- Messages over 64 tokens require review because the encoder truncates them.
- If the highest cosine similarity to any learned class vector is below 0.3735, flag a possible out-of-scope request. This is the second percentile on the banking validation split.
- Otherwise, require a calibrated score of at least 0.75. The search takes the lowest threshold from 0.50 through 0.99 in steps of 0.01 achieving 97% validation accuracy on at least 100 accepted rows.
- A routing decision assigns a label inside Relay. There is no external helpdesk integration. Reviewers can choose any intent or out of scope. Decisions do not automatically retrain the model.

| Held-out set | Count | Result |
| --- | ---: | --- |
| BANKING77 | 3,080 | 2,686 auto-routed, 394 sent for review |
| Auto-routed subset | 2,686 | 2,622 correct, 64 wrong |
| CLINC out-of-scope test | 1,000 | 979 sent for review, 21 incorrectly auto-routed |

Similarity alone flagged 97.4% of CLINC examples. The combined review policy intercepted 97.9%. CLINC targets another assistant domain and is a proxy for unrelated traffic. These rates do not establish performance on actual bank traffic, adversarial messages or multilingual support. [Policy](reports/policy.json) · [Routing audit](reports/audit.json)

## Serving and monitoring

| Method and path | Purpose |
| --- | --- |
| GET /health | Readiness |
| POST /api/tickets | Submit a JSON message and persist the decision |
| GET /api/tickets?status=pending | Up to 100 tickets per status, oldest pending first |
| POST /api/tickets/{id}/resolve | Finalize once with an intent, returning HTTP 409 on duplicate resolution |
| POST /api/explain | Compute word contributions without creating a ticket |
| GET /api/overview | Model policy, evaluation results and live queue statistics |

```bash
curl -sS http://127.0.0.1:8787/api/tickets -H 'Content-Type: application/json' \
  -d '{"message":"My card payment was declined"}'
```

**Explanations.** A custom implementation of the LIME approach masks word presence across 128 perturbations and fits a proximity-weighted ridge regression to the top class score. The dashboard displays signed coefficients and the local in-sample R². The first 32 distinct words are eligible. These effects approximate local behavior and can be unreliable for correlated words or low-fidelity fits.

**Drift.** Compare up to 200 recent top-label predictions for the same checkpoint with the 1,001 validation predictions using Jensen–Shannon distance in base 2. After 50 tickets, flag values above the 99th percentile of 1,000 simulated windows drawn from the reference mix. This detects changes in predicted label distribution. Accuracy drift needs representative ground truth, which selective reviews alone cannot supply.

**Data handling.** Only pending messages retain text in the queue. Resolution sets that field to NULL. This is logical deletion and does not guarantee forensic erasure. Scores, intents and timestamps remain locally. Use one worker and one persistent SQLite volume. The service serializes inference and explanations. No load or concurrency capacity is claimed.

## Cost of inference

| Model | Median | p95 | Peak process RSS |
| --- | ---: | ---: | ---: |
| TF-IDF | 0.31 ms | 0.37 ms | 163 MiB |
| MiniLM | 4.42 ms | 6.59 ms | 366 MiB |

Measured on macOS ARM64 CPU in separate processes with identical single-message samples, 10 warmups and 200 timed predictions. Times include preprocessing and exclude startup, HTTP, storage and explanations. RSS includes imported libraries and data. [Benchmark details](reports/benchmark.json)

## Reproducibility and tracking

`make all` trains both models, regenerates the comparison, calibrates the router, runs benchmarks, logs two MLflow runs and executes tests. `make test` uses existing checkpoints. `python quality.py` runs the same regression gates as CI. Run inside the activated environment when calling Python directly.

Use `python experiments.py` to read local MLflow runs. The lightweight client logs metrics, hyperparameters, validation history and evaluation artifacts under the ignored mlruns directory. Set MLFLOW_TRACKING_URI only for a trusted tracking service. Individual support tickets are excluded. The current workflow imports the finished run reports, so failed training runs are visible in build logs only.

## Held-out results

| Model | Macro F1 | Accuracy | Errors / 3,080 |
| --- | ---: | ---: | ---: |
| TF-IDF + logistic regression | 0.8895 | 88.93% | 341 |
| Fine-tuned MiniLM | **0.9275** | **92.76%** | **223** |

MiniLM gained 3.81 macro F1 points and made 118 fewer errors. It corrected 192 baseline mistakes, missed 74 messages the baseline got right, and shared 149 errors with the baseline. Macro F1 is the unweighted average of the 77 class F1 scores. Each class has 40 test messages.

A paired bootstrap resampled each intent’s 40 test examples with replacement 2,000 times. The 95% percentile interval for MiniLM’s macro F1 improvement was +2.81 to +4.82 points, conditional on these trained models. [Paired analysis](reports/paired.json)

### Where the models struggle

Counts below run from the annotated intent to the predicted intent. Each row represents a subset of the 40 examples for that true intent.

| True intent | Predicted instead | TF-IDF | MiniLM |
| --- | --- | ---: | ---: |
| verify_my_identity | why_verify_identity | 6 | 2 |
| top_up_reverted | top_up_failed | 5 | 2 |
| pending_transfer | balance_not_updated_after_bank_transfer | 3 | 6 |
| declined_transfer | declined_card_payment | 2 | 5 |

“**What can I use to verify my identify?**” asks what evidence to provide. The baseline predicted a question about *why* verification is required. Both intents share words like “verify” and “identity,” so distinguishing purpose from procedure matters.

“**How long for money transfer to show?**” is labeled as a pending transfer. MiniLM predicted a balance that had not updated. The sentence leaves out whether the sender is checking transaction status or the recipient is waiting for funds. A support agent could ask which side of the transfer the customer is checking.

Some labels also warrant review. One example labeled `declined_transfer` explicitly describes a credit card purchase being declined. MiniLM predicted `declined_card_payment`. The evaluation keeps the official labels unchanged. These are interpretations of individual errors, not causal explanations of model behavior.

## Command-line comparison

Use Python 3.11. The trained weights are in the local models directory and excluded from Git. From this project directory, try a message with the prepared environment.

```bash
.venv/bin/python predict.py "My card payment was declined"
```

The CLI prints the three highest scoring intents for each model. CLI scores are uncalibrated and should not be compared as probabilities of correctness across models. Both models always choose a banking intent, even for unrelated text. Use synthetic messages without private banking details.

### Reproduce from a fresh checkout

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python baseline.py
python minilm.py
python evaluate.py
python calibrate.py
python benchmark.py
python track.py
python -m unittest -v
python predict.py "My card payment was declined"
```

The first training run downloads the pinned dataset and encoder from Hugging Face. Subsequent evaluation and inference use local files. Load only trusted joblib artifacts. Training selects CUDA when available, otherwise CPU. Set RELAY_DEVICE=mps to opt into Apple acceleration on compatible hardware. The reported run used CPU. Hardware and library changes can affect results.

## Experiment design

- [PolyAI BANKING77](https://huggingface.co/datasets/PolyAI/banking77) provides 10,003 training and 3,080 test examples. The loader checks SHA-256 digests and uses the label order embedded in the Parquet files. The official splits have no exact message overlap after lowercasing.
- A stratified split with seed 42 gives both models the same 9,002 fitting and 1,001 validation rows. The vectorizer, classifier and class centroids see only fitting rows. The official test set is reserved for reporting.
- The baseline uses lowercase word unigrams and bigrams, sublinear term frequency, L2 normalization and multinomial logistic regression with C=8 and the SAGA solver. Validation macro F1 was 0.8759.
- The transformer starts from [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). It truncates at 64 tokens and caches outputs of the frozen first five blocks. The sixth block and cosine classification head are trained jointly, updating 1,804,032 parameters. The head starts from normalized class centroids of mean-pooled embeddings. Logits use a cosine scale of 30.
- AdamW uses learning rates of 0.00005 for the last block and 0.001 for the head, with batches of up to 64. Epoch 3 of 5 had the highest validation macro F1 (0.9243). Inference runs the entire encoder from raw text.

[Training history](reports/training.json) records validation scores. [Detailed metrics](reports/metrics.json) contains precision, recall, F1, support and both confusion matrices. Matrix rows are true labels and columns are predictions, ordered by the corresponding intents object.

## Attribution

BANKING77 is by PolyAI, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The report reproduces test messages and adds predictions and metrics. See Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807). The MiniLM checkpoint is from Sentence Transformers under Apache 2.0.

Out-of-scope evaluation uses [CLINC150](https://github.com/clinc/oos-eval) by Larson et al., specifically the 1,000 oos_test rows in data_full.json. The loader verifies a SHA-256 digest. The explanation method follows [Ribeiro, Singh and Guestrin](https://arxiv.org/abs/1602.04938).
