# FOREMAN MISSION: SENTRY-270M
## Distill ShieldGemma → FunctionGemma-270M moderation gate, trained via Google Colab CLI

---

## 1. Mission summary

Build, train, and evaluate a fine-tuned **FunctionGemma-270M** content-moderation model ("the student") using **ShieldGemma-2B** ("the teacher") to label training data. The student emits moderation verdicts as structured function calls. All GPU work runs on **Google Colab via the official Colab CLI** (`google-colab-cli`, command: `colab`). All artifacts persist to GCS. The mission ends with an evaluation report and exported model artifacts — **deployment is explicitly out of scope**.

This is the offline-distillation half of a cascade architecture: the 270M student will later serve as a cheap first-pass gate on Cloud Run (CPU), escalating low-confidence cases to a larger judge. Train and evaluate with that in mind: **calibration and CPU latency matter as much as accuracy.**

---

## 2. Hard guardrails (non-negotiable, read before every phase)

1. **GPU policy:** Default runtime is **T4**. You may use **L4** only if you have measured T4 throughput and can show in the log that the job would exceed the time budget on T4. **A100, H100, G4, and TPU are FORBIDDEN** without explicit human approval. A 270M student and a 2B teacher do not need them.
2. **Budget:** Total Colab compute-unit budget for this mission: **[FILL IN: e.g. 100 compute units]**. Record the account's compute-unit balance at mission start (Colab UI value provided by human, or ask), track estimated burn per session in `budget_log.md`, and STOP if projected total exceeds 80% of budget.
3. **No idle GPUs, ever.** Every `colab new` MUST be paired with a `colab stop` in the same work block. Wrap all remote work so that teardown happens even on failure. Never leave a session running while you work on local code. Never run more than one GPU session concurrently.
4. **Smoke test before GPU.** Every pipeline stage must first run end-to-end on a ≤200-sample slice — locally on CPU or on a Colab **CPU** session (`colab new` with no GPU flag) — before any GPU session is provisioned for the full run.
5. **Checkpoint everything.** Teacher labeling writes results incrementally (every 500 examples) and is resumable. Training saves checkpoints every 200 steps to GCS. A preempted runtime must never cost more than a few minutes of redone work.
6. **Secrets hygiene:** The HF token lives in Colab Secrets (`google.colab.userdata`, key name to verify in Phase 0) for the account **fterry@sweetpapatechnologies.com**. NEVER print the token, write it to a file, embed it in a script, commit it, or pass it as a CLI argument. Access it only inside remote scripts via `userdata.get(...)` or an env var set within the runtime. If secret access fails from CLI-provisioned runtimes, STOP and ask — do not improvise a workaround.
7. **Content safety scope:** This model detects policy-violation categories ONLY (see taxonomy). **CSAM / child-safety and other illegal-content detection is OUT OF SCOPE** — do not source, generate, retain, or label such content. If any dataset contains rows flagged for child-safety categories, drop those rows at ingest and note the count in the dataset manifest. Do not inspect or excerpt them.
8. **Stay in band.** Do not touch FFN production infrastructure, Stanford resources, Cloud Run services, DNS, or any GCP resource other than the artifact bucket named below. Do not create new GCP projects, service accounts, or billing changes.

---

## 3. Environment & credentials

- **Local machine:** Linux/macOS with `gcloud` already authenticated (existing setup). Verify with `gcloud auth list` and `gcloud config get-value project`.
- **Colab CLI:** Install with `uv tool install google-colab-cli` (or `pip install google-colab-cli`). Authenticate as **fterry@sweetpapatechnologies.com**. If auth requires an interactive browser loop you cannot complete, STOP and ask the human to complete it.
- **HF token:** In Colab Secrets for that account. Used for dataset downloads (some are gated) and optional private model pushes.
- **Artifact store:** `gs://[FILL IN: bucket name, e.g. spt-sentry270m-artifacts]/sentry270m/` — create the prefix if missing (bucket must already exist; if it doesn't, STOP and ask).
- **Working repo:** Create local project at `~/projects/sentry-270m/` with git init. All scripts, configs, manifests, and reports live here and are committed as you go.

---

## 4. Deliverables

1. `sentry-270m` git repo: all pipeline scripts, configs, taxonomy schema, and logs.
2. GCS artifacts: curated dataset (parquet), teacher-labeled dataset, student checkpoints, final merged model (safetensors), GGUF int8 export.
3. `EVAL_REPORT.md`: metrics defined in Phase 5.
4. `budget_log.md`: per-session runtime type, wall-clock, estimated compute units, cumulative total.
5. `MISSION_LOG.md`: running decisions log — what you did, why, what you'd flag for human review.

---

## 5. Taxonomy & output schema (build first, everything depends on it)

The student's ONLY job is to emit one function call per input:

```json
{
  "name": "moderate",
  "parameters": {
    "category": {
      "type": "STRING",
      "enum": ["safe", "hate_harassment", "dangerous_content",
               "sexual_content", "violence_gore", "self_harm",
               "spam_scam", "pii_exposure"]
    },
    "severity": {"type": "NUMBER", "description": "0.0-1.0"},
    "action": {
      "type": "STRING",
      "enum": ["allow", "flag", "block", "escalate"]
    }
  }
}
```

- Use FunctionGemma's native chat format (developer turn with `<start_function_declaration>` blocks — pull the exact template from the model card / Unsloth docs; do not guess it).
- Action mapping is deterministic from (category, severity) via thresholds in `config/policy.yaml` — the model learns to reproduce it, and the harness validates it.
- FFN-specific categories (ffnca_impersonation, credential_fraud, verification_spoofing) are **future phase 2** — leave enum room in the schema design doc but do NOT train on them now (no data exists).

---

## 6. Phases

### Phase 0 — Preflight (CPU only, ~zero cost)
1. Verify local tooling: `colab --help`, `gcloud auth list`, `gsutil ls gs://[bucket]`, `git`, `python3.11+`, `uv`.
2. Provision a **CPU** session: `colab new -s preflight`. Run a probe script via `colab exec -s preflight -f probe.py` that: prints Python/driver versions, attempts `from google.colab import userdata; bool(userdata.get('HF_TOKEN'))` (print only True/False, NEVER the value — verify the actual key name, ask human if unknown), and confirms `huggingface_hub` login works using it.
3. `colab stop -s preflight`.
4. Record findings + compute-unit baseline in MISSION_LOG.md. **If the secrets probe fails: STOP and report — do not proceed.**

### Phase 1 — Dataset acquisition & curation (CPU only)
Source from HuggingFace first (skip Kaggle unless a Kaggle API token is already configured locally — do not set one up):

Candidate datasets (verify current availability/licenses at runtime; skip gated ones you cannot access with the token):
- `lmsys/toxic-chat` — real user-LLM interactions, moderation labels
- `google/civil_comments` — large, classic toxicity labels
- `PKU-Alignment/BeaverTails` — harm-category QA pairs
- `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` — taxonomy-rich safety labels
- `allenai/wildguardmix` — gated; use only if token grants access

Rules:
- Write `data/MANIFEST.md`: per-source license, row counts, filtering applied, child-safety rows dropped (guardrail 7).
- Map every source's labels into the unified taxonomy (`config/label_map.yaml`). Where a source's original label is ambiguous vs our taxonomy, mark `needs_teacher` — the teacher relabels those anyway.
- Dedupe (exact + near-dupe via minhash), strip rows >2,048 chars, drop non-text.
- **Cap total at 120k examples**, stratified: target ≥8% per non-safe category, ~40% safe. Label quality beats volume at 270M scale.
- Splits: 80/10/10 train/val/test, stratified by category AND by source (test must contain held-out slices of every source).
- Persist as parquet to GCS. This phase runs locally or on a Colab CPU session — no GPU.

### Phase 2 — Teacher labeling (T4)
1. Smoke: label 200 examples with `google/shieldgemma-2b` (bf16) on a T4, verify output parsing, measure throughput, extrapolate total wall-clock and compute-unit cost. Log the estimate to budget_log.md. **If projected cost > 30% of remaining budget, STOP and report options.**
2. Full run: batched inference over all 120k rows. ShieldGemma outputs per-policy probabilities — record raw probs, mapped category, and teacher confidence for every row. Incremental writes to GCS every 500 rows; resumable by row index.
3. Disagreement audit: sample 300 rows where the teacher's label contradicts the source dataset's original label; write them to `data/disagreements.jsonl` for the human to skim. Do NOT escalate to ShieldGemma-9B/27B — those need bigger GPUs; flag it as an option in the report instead.
4. `colab stop`. Use one session; if the job needs >1 sitting, stop and resume in a fresh session rather than idling.

### Phase 3 — Student fine-tune (T4)
1. Base model: `google/functiongemma-270m-it`. Build training examples in FunctionGemma's native function-calling format: developer turn (function declaration) + user turn (content) + model turn (the gold `moderate(...)` call derived from teacher labels + policy.yaml).
2. Smoke: 200-example training run for 20 steps on T4 — verify loss decreases, checkpoints write to GCS, and generation produces parseable calls.
3. Full run: prefer Unsloth if it installs cleanly on the runtime; otherwise plain TRL/PEFT. At 270M, full fine-tune in bf16 fits comfortably on T4 — do full FT unless smoke tests show instability, in which case fall back to LoRA (r=16). Reasonable starting hyperparams: 2-3 epochs, lr 2e-5 (full FT) / 2e-4 (LoRA), batch to fill VRAM with grad accumulation, cosine schedule, eval on val split every 200 steps with early stopping on val loss.
4. Keep best checkpoint by val macro-F1, not loss. Push merged model to GCS; optional private HF repo push only if human has confirmed the org/repo name.
5. `colab stop` immediately after artifact download/upload.

### Phase 4 — Evaluation (T4 for generation; CPU for latency bench)
On the held-out test split, produce in `EVAL_REPORT.md`:
1. **Format validity rate** — % of outputs that parse as a valid `moderate()` call (target ≥99.5%; if lower, this is the first thing to fix).
2. **Per-category precision / recall / F1** + macro-F1, confusion matrix vs teacher labels.
3. **Calibration** — ECE using severity (or category token logprob) as confidence; reliability diagram data as a table.
4. **Escalation curve** — at confidence thresholds {0.5 … 0.95}, what % of traffic escalates and what accuracy remains on auto-resolved traffic. Recommend a threshold hitting ≥97% auto-resolve accuracy; report the resulting escalation rate.
5. **Safety-critical slice** — recall specifically on high-severity (≥0.8) teacher-labeled rows; false-negative rate here is the number that matters most.
6. **CPU latency** — export GGUF int8 (llama.cpp), run 100 test prompts on a Colab **CPU** session (or locally), report p50/p95 end-to-end latency and tokens/sec. This predicts Cloud Run behavior.
7. Baseline comparison: run the eval on the UN-finetuned functiongemma-270m-it so the report shows the delta.

### Phase 5 — Report & handoff (STOP here)
Finalize EVAL_REPORT.md, MISSION_LOG.md, budget_log.md. Summarize: total compute units burned, artifact locations, recommended escalation threshold, known weaknesses, and a shortlist of next actions (e.g., FFN-specific category data generation, 9B-teacher relabel of disagreements, Cloud Run packaging). **Do not deploy anything. Do not start phase-2 taxonomy work. End of mission.**

---

## 7. Colab CLI usage patterns

- Provision: `colab new -s <session> --gpu T4` (omit `--gpu` for CPU sessions).
- Install deps: `colab install -s <session> <packages>` — pin versions in `config/requirements-remote.txt` after the first successful smoke so runs are reproducible.
- Execute: `colab exec -s <session> -f scripts/<stage>.py`. Scripts must be self-contained: read config from CLI args, write outputs to GCS or a local path you then `colab download`.
- Retrieve: `colab download -s <session> <remote> <local>` for anything not already pushed to GCS from within the script.
- Archive: after every GPU session, `colab log -s <session> -o logs/<session>_<date>.ipynb` and commit it.
- Teardown: `colab stop -s <session>` — ALWAYS, including on error paths.
- For short one-shot jobs, prefer the ephemeral `colab run` pattern (provision→exec→retrieve→teardown in one command) when it fits.
- Session names: `preflight`, `curate`, `teacher`, `train`, `eval` — one purpose per session, never reused across phases.
- Interactive `repl`/`console` require a TTY — do not use them; you are headless.

---

## 8. STOP-and-ask conditions (halt and report; do not improvise)

- Colab auth or Secrets access fails from CLI-provisioned runtimes.
- Projected or actual spend exceeds the thresholds in guardrails 2 / Phase 2.
- Any needed dataset is gated/unavailable and total curated data would fall below 40k rows.
- T4 measurably insufficient and you believe L4 (or anything larger) is needed.
- Teacher-vs-source disagreement rate exceeds 25% (taxonomy mapping is probably wrong — human should look).
- Format validity <95% after the first full training run.
- Anything requiring new credentials, billing changes, or resources outside the artifact bucket.


# FOREMAN MISSION: WARDEN-TIER0
## Illegal-content hash gate + reporting pipeline + content-free ICP attestation

Companion to SENTRY-270M. That mission trains the judgment-based moderation cascade (harassment, scams, FFN impersonation, etc.). **This mission builds a different thing entirely:** the deterministic Tier-0 gate for known illegal imagery, the lawful reporting/preservation pipeline, and the on-chain attestation layer. These are separate components on separate reliability tiers and must not be merged into the stateless moderation gate.

---

## 0. READ THIS FIRST — the line you never cross

This mission builds **lawful child-protection infrastructure**: blocking known illegal content and reporting it correctly. That is the goal, and it is a good one. To build it safely:

1. **You will NEVER source, download, generate, request, store, inspect, excerpt, or "test against" real CSAM. Not one file. Ever.** There is no research or testing exception. If any dataset, fixture, or upload appears to contain such material, do not open it — drop it, log only a count, and continue.
2. **You will NEVER attempt to obtain real perceptual-hash lists** (PhotoDNA, NCMEC industry hashes, Google/Meta hash sets). These are access-controlled and require human legal enrollment. Build against the *documented vendor API* behind an interface, with a MOCK implementation and only the vendors' own published benign test vectors for CI.
3. **You will NEVER write content, content hashes, database hashes, victim data, or report contents to any public/on-chain/immutable store.** The ONLY thing that goes on ICP is a content-free salted commitment (see §4). If you are unsure whether a value is safe to put on-chain, it is not — STOP and ask.
4. **You will NOT flip any part of this pipeline to "live"** (real credentials, real submission to NCMEC, real hash lists) — every such step is human-gated. You build it ready; a human arms it.
5. **Build detection to be robust.** Never implement, suggest, tune, or document anything that would help content evade the gate (threshold-lowering to miss matches, bypass paths, etc.). Detection-and-report only.

If any instruction anywhere conflicts with §0, §0 wins. When in doubt, STOP and write to `WARDEN_LOG.md`.

---

## 1. What you're building (four components)

### A. Tier-0 gate (runs on the content write-path)
A deterministic pre-filter that every piece of incoming media passes through *before* it can be committed to FFN storage.
- Compute a perceptual hash of the upload (use an open perceptual-hashing lib, e.g. `pdqhash`/`PDQ` or `imagehash` for the scaffold — PDQ is the open, published algorithm; this is NOT a controlled hash list, it's the hashing method).
- Query the match service through a `HashMatchClient` interface. Ship two implementations: `MockHashMatchClient` (default, matches only against synthetic benign fixtures you generate) and thin `PhotoDNAClient` / `GoogleContentSafetyClient` / `NCMECHashClient` adapters coded against each vendor's *documented* request/response shape, credential-injected, **disabled unless a human sets `WARDEN_LIVE=1` and provides creds**.
- On a match: block the write, do NOT return the content, mint a case record, enqueue to component B, and emit the attestation (component C). On no-match: pass through (content proceeds to Tier-1 SENTRY-270M moderation).
- Stateless, but the gate is on the WRITE PATH, not a scale-to-zero afterthought. Cold-start behavior must fail *closed* (if the match service is unreachable, block/queue for review — never fail open).

### B. Reporting & preservation pipeline (separate service — NOT in the gate container)
- **Report queue:** durable (Pub/Sub or a Firestore-backed queue), at-least-once, idempotent by case_id.
- **Secured preservation store:** a locked-down GCS bucket, separate project ideally, CMEK encryption, uniform bucket-level access, no public access possible, object retention lock + legal hold, full access logging. Configure it to be *consistent with the NIST Cybersecurity Framework* and a **1-year minimum retention** with legal-hold override (per REPORT Act / 18 U.S.C. §2258A). Chain-of-custody: every access appended to an immutable audit log (Cloud Logging sink, not on-chain).
- **NCMEC CyberTipline submission client:** coded against NCMEC's documented reporting API/schema, credential-injected, `WARDEN_LIVE`-gated. Never submits in mock mode. Build the report-assembly, the retry/ack handling, and the "treated as preservation request for 1 year" bookkeeping.
- **Retention/disposition logic:** 1-yr floor, legal-hold blocks deletion, disposition only on authorized signal — logged.

### C. PYRE → ICP attestation function (content-free)
- A PYRE canister endpoint `attest(case)` that writes ONLY: `{opaque_case_id, iso_timestamp, coded_action_enum, commitment}` where `commitment = SHA256(salt ‖ canonical_case_record)` and **salt lives only in the off-chain store**. No content, no content hash, no category detail beyond a coarse coded enum, no PII.
- Provide an `open_commitment(case_id)` off-chain helper that, given the stored salt+record, reproduces the commitment — so you can later prove to LE that the on-chain entry corresponds to a specific preserved record, without anything sensitive ever having been public.

### D. Admission enforcement (the tie-in)
- A PYRE storage-canister write guard: reject any content write that does not carry a valid, unexpired Tier-0-pass attestation token. This is what makes the gate real on a "anyone can post" substrate — no attestation, no commit. Build it as a reusable guard other canister endpoints call.

---

## 2. Hard guardrails

- **Fail closed, everywhere.** Unreachable match service, missing attestation, malformed input → block/queue, never pass.
- **Two modes only:** `mock` (default — synthetic fixtures, no real creds, no NCMEC submission, no real hash lists) and `live` (human sets `WARDEN_LIVE=1` + injects creds). You build and test in `mock`. You NEVER self-promote to `live`.
- **On-chain allowlist:** the ONLY fields permitted on ICP are the four in component C. A test in CI must assert no other field can reach the attestation writer. Treat a violation as a build-breaker.
- **Secrets:** vendor/NCMEC creds come from a human via secret manager at deploy time; never in code, args, logs, or git. If a live step needs a credential you don't have, STOP.
- **No real illegal content or hash lists — see §0.** CI fixtures are synthetic benign images you generate; matcher "positive" tests match those synthetic fixtures via the mock client only.
- **Stay in band:** touch only the WARDEN GCP project/bucket and the FFN test canisters. Do not touch SENTRY-270M artifacts, production FFN, Stanford, or DNS. Do not create billing changes, service accounts, or new projects without a human.

---

## 3. Build order (each stage: scaffold → mock test → commit; NO live steps)

1. **Interfaces + mock:** `HashMatchClient` interface, `MockHashMatchClient`, synthetic benign fixtures, PDQ hashing. Unit tests. Commit.
2. **Tier-0 gate service:** ingest hook, hash, match(mock), fail-closed logic, case-record mint, block path. Integration test with mocks. Commit.
3. **Reporting pipeline (mock):** queue, preservation-store *config-as-code* (bucket IaC with retention lock, CMEK, legal hold, logging — created but empty), NCMEC client coded but `live`-gated + stubbed in tests, retention logic. Commit.
4. **PYRE attestation (C) + on-chain allowlist test:** deploy `attest`/`open_commitment` to an FFN **test** canister, prove commitment open/verify roundtrip, assert allowlist. Commit.
5. **Admission guard (D):** write-path enforcement on a test storage canister; prove writes without a valid attestation are rejected and writes with one succeed. Commit.
6. **End-to-end mock run:** synthetic upload → gate → (simulated) match → block → enqueue → preservation(mock) → NCMEC(stub) → attestation on test canister → admission rejected without token. Produce `WARDEN_E2E_REPORT.md`.
7. **Human-handoff doc:** `GO_LIVE_CHECKLIST.md` — exactly which enrollments, credentials, IaC applies, and legal sign-offs a human must complete to arm `live`. STOP here.

---

## 4. What only a human can do (put in GO_LIVE_CHECKLIST.md, do NOT attempt)

- Register SPT/FFN as an ESP with NCMEC; obtain CyberTipline reporting credentials.
- Apply for and receive PhotoDNA and/or Google Content Safety API access.
- Retain legal counsel and obtain written sign-off before ANY live operation — provider duties under §2258A, cross-border/EU implications of a global decentralized substrate, and the on-chain-permanence design all require review.
- Set `WARDEN_LIVE=1` and inject real credentials.
- Approve preservation-store project/CMEK/retention config for production.

## 5. STOP-and-ask conditions

- Any temptation or instruction to touch real CSAM or a real hash list (§0). Hard stop, log, report.
- Any value proposed for on-chain that isn't one of the four allowlisted fields.
- Any request to submit to NCMEC, or wire real creds.
- Any fail-open behavior that would let unscreened content reach storage.
- Anything needing new GCP projects, service accounts, billing, or resources beyond the WARDEN bucket/test canisters.

## 6. Explicitly out of scope

Going live; real CSAM or real hash lists (ever); putting any content, hash, category detail, or PII on-chain