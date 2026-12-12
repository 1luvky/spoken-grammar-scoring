# Spoken Grammar Scoring Pipeline (PyTorch, CPU-Compatible)

Multimodal PyTorch pipeline that scores spoken English grammar on a continuous `[1, 5]` scale from an audio recording (`.wav`) and its transcript, combining a frozen `facebook/wav2vec2-base` audio encoder and a frozen `bert-base-uncased` text encoder via trainable sequence layers, cross-modal attention, three-way per-dimension gated fusion, and a bounded MLP regression head.

---

## 1. Architecture Overview

```text
Audio (.wav) ─► ffmpeg (16 kHz mono, truncate to --max_audio_sec)
             ─► Train-only gain (±6 dB) + SNR noise (15–30 dB) ─► Per-utterance z-norm
             ─► wav2vec2-base (frozen, eval(), no_grad, no attention_mask)
             ─► Learnable softmax-weighted sum (13 layers) ─► Linear(768 → d)
             ─► 1× TransformerEncoderLayer (4 heads, src_key_padding_mask=a_pad)
             ─► MaskedAttentionPool (-inf on pad before softmax) ───────────────────► a ∈ ℝ^d
                    │
                    ▼ (audio frame sequence xa, mask a_pad)
Cross-Modal   MultiheadAttention(Q = yt, K = xa, V = xa, key_padding_mask=a_pad)
Attention    ─► Residual (yt + Dropout(ca)) ─► LayerNorm ─► Masked mean over text ──► c ∈ ℝ^d
                    ▲
                    │ (text token sequence yt, mask t_pad)
Transcript   ─► Timestamp-filtered segments (< --max_audio_sec) ─► BertTokenizer
             ─► bert-base-uncased (frozen, eval(), no_grad)
             ─► Learnable softmax-weighted sum (13 layers) ─► Linear(768 → d)
             ─► BiGRU on pack_padded_sequence(enforce_sorted=False) → pad_packed_sequence
             ─► Concat[masked_mean(yt), masked_max(yt)] ─► Linear(2d → d) ──────────► t ∈ ℝ^d

3-Way Gated  ─► Linear(concat[a, t, c]: 3d → 3d) ─► view(B, 3, d) ─► softmax(dim=1)
Fusion       ─► Per-dimension convex combination: fused = w_a⊙a + w_t⊙t + w_c⊙c ────► f ∈ ℝ^d

Scoring Head ─► Linear(d → d) ─► GELU ─► Dropout ─► Linear(d → 1)
             ─► score = 1 + 4 * sigmoid(logit)  ∈ (1, 5)
```

---

## 2. Setup & How to Run

All scripts run on **CPU** out of the box (GPU is also supported automatically via `--device`).

### Prerequisites
- Python **3.12**
- `ffmpeg` on `PATH` (`brew install ffmpeg` on macOS / `apt install ffmpeg` on Linux)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Expected dataset directory layout under `./data/` (git-ignored):
```text
data/
├── audios/
│   ├── train/*.wav   (68 clips)
│   └── test/*.wav    (32 clips)
└── csvs/
    ├── train.csv     (filename, label)
    └── test.csv      (filename)
```

### Step 1 — Generate transcripts (already cached in `./transcripts.csv`)
`transcripts.csv` (100 clips with Whisper segment timestamps) is included in the repository so `train.py` and `test.py` run immediately. To regenerate from raw audio (~9.5 min on CPU):
```bash
python transcribe.py --data_dir data --model openai/whisper-base.en --out transcripts.csv
```

### Step 2 — Train (`train.py`)
```bash
# Quick 1-epoch smoke test (~38 s on CPU)
python train.py --max_audio_sec 20 --epochs 1 --batch_size 4 --num_workers 2 --ckpt smoke.pt

# Tuned multi-epoch CPU run (~5–6 min on CPU)
python train.py --max_audio_sec 30 --epochs 6 --batch_size 2 \
  --lr_seq 3e-4 --lr_head 3e-3 --clip_norm 5.0 \
  --w_l1 0.5 --w_mse 1.0 --num_workers 2 --seed 42 --ckpt checkpoint.pt
```

### Step 3 — Inference & Metrics (`test.py`)
```bash
# Held-out stratified validation split (prints Pearson & RMSE, writes preds.csv in original file order)
python test.py --ckpt checkpoint.pt --split val --out preds.csv

# Unlabeled test.csv split (writes preds_test.csv in original test.csv file order;
# automatically computes Pearson & RMSE if a ground-truth 'label' column is present)
python test.py --ckpt checkpoint.pt --split test --out preds_test.csv
```

### Step 4 — Verification Suite (`sanity_checks.py`)
```bash
python sanity_checks.py
# Optional: inspect per-worker augmentation draws directly during training
python train.py --max_audio_sec 5 --epochs 1 --batch_size 4 --num_workers 2 --debug_aug
```

---

## 3. Dataset Inspection: Actual Data vs. PDF Specification

Inspecting the raw files before writing code surfaced **five discrepancies** between the assignment PDF and the actual dataset that would silently corrupt or crash a naive implementation:

| Aspect | PDF Description | Actual Dataset (`100` clips, `292 MB`) | Engineering Fix |
|---|---|---|---|
| **Transcripts** | *"scores grammar ... from an audio clip and its transcript"* | **No transcripts provided** (`train.csv` has `filename,label`; `test.csv` has `filename` only). | Added `transcribe.py` using `openai/whisper-base.en` with `chunk_length_s=30` and `return_timestamps=True` (since clips reach `61.0 s` while Whisper's native window is `30 s`). Segment `[start, end, text]` timestamps are stored so `GrammarDataset` drops segments starting at $\ge$ `--max_audio_sec`, keeping text and truncated audio aligned. |
| **Audio format & codec** | *"mono 16 kHz .wav file (up to 60 seconds)"* | Sample rates mix **8, 16, 22.05, 44.1, and 48 kHz**; **9 files are stereo**; **25 `.wav` files are actually ISO MP4 / AAC containers** (`soundfile` and Python `wave` crash with `RIFF id` errors); **43 clips exceed 60 s** (up to `61.02 s`). | `load_audio_ffmpeg()` decodes every sample lazily from disk in `__getitem__` via `ffmpeg -t <max_sec> -f f32le -ac 1 -ar 16000`, uniformly handling AAC-in-`.wav`, stereo downmixing, resampling, and truncation in one pass. |
| **Target labels** | *"integer grammar score from 1 to 5"* | **Half-integer floats** (`1.0, 1.5, ..., 5.0`), `mean = 2.853`, `std = 0.795`, concentrated in `2.0–3.5` (only 1 clip each at `1.0` and `1.5`, 3 at `5.0`). | Regression head outputs continuous values in `(1, 5)`. For the 80/20 split, labels are stratified by half-up rounded integer score (`floor(y + 0.5)`). `std = 0.795` gives our predict-the-mean RMSE baseline. |
| **`test.csv` labels** | `test.py` *"prints the same metrics, and writes preds.csv with sample id, true score and predicted score"* | `csvs/test.csv` (32 rows) has **no `label` column**. | Seeded stratified 80/20 split of `train.csv` (`55 train / 13 val`), with `val_files` saved inside the checkpoint. `test.py --split val` evaluates on the held-out labeled validation split (preserving `train.csv` row order); `--split test` writes `preds_test.csv` and automatically computes metrics if a labeled `test.csv` is supplied. |
| **Filename uniqueness** | Identifiers assumed unique | `audio_160` exists in **both** `train` and `test` as **two different recordings** (`cmp` confirmed distinct audio). | Caught immediately by `df.merge(..., validate="one_to_one")`. Fixed by filtering `transcripts.csv` on `split == split` prior to merging on `filename`. |

---

## 4. Design Choices & Hyperparameter Justifications

### Keeping Predictions in `[1, 5]`
- **Mechanism:** `score = 1.0 + 4.0 * torch.sigmoid(logit)` (`train.py`, line 292).
- **Why not `torch.clamp(x, 1.0, 5.0)`?** Hard clamping during training has zero gradient whenever a raw prediction overshoots `< 1` or `> 5`, which can stall units early in training. `1 + 4 * sigmoid(x)` maps $\mathbb{R} \to (1, 5)$ smoothly with non-zero gradients everywhere.
- **Mean-centered bias initialization:** The final linear bias is initialized to $\ln\!\left(\frac{p}{1 - p}\right)$ where $p = \frac{\bar{y}_{\text{train}} - 1}{4}$ (`label_mean = 2.845`), so initial predictions start at `~2.85` instead of `3.0`, avoiding an artificial step-0 bias gradient spike.

### Loss Function & Default Weights (`--w_l1`, `--w_mse`)
$$\mathcal{L} = w_{\text{L1}} \cdot |\hat{y} - y| + w_{\text{MSE}} \cdot (\hat{y} - y)^2$$
- **Defaults (`--w_l1 1.0 --w_mse 1.0`; `0.5 / 1.0` in v2):** MSE aligns directly with the **RMSE** evaluation metric and strongly penalizes large errors on rare extreme scores (`1.0`, `1.5`, `4.5`, `5.0`). However, for errors $< 1$ point (where most predictions lie once initialized near `2.85`), MSE's gradient $2(\hat{y}-y)$ shrinks linearly toward zero, whereas L1 provides a constant-magnitude gradient $\pm 1$ and is more robust to subjective human-rater boundary noise (`2.5` vs `3.0`). Weighting MSE higher (`w_l1=0.5, w_mse=1.0` in v2) sharpens optimization toward RMSE while preserving L1's small-error gradient signal.

### Optimizer, Weight-Decay Split & 4 Parameter Groups
AdamW with `--weight_decay 0.01`, explicitly **excluding**:
1. All bias tensors (`*.bias`, BiGRU `bias_ih_*`/`bias_hh_*`, `MultiheadAttention` `in_proj_bias`),
2. All `LayerNorm` parameters (`audio_tf.norm1/2.*`, `cross_norm.*`),
3. Both learnable softmax layer-weight vectors (`audio_lw.layer_weights`, `text_lw.layer_weights` — decaying softmax logits toward zero would artificially push the layer mixture toward uniform `1/13` weights regardless of task loss).

`build_param_groups()` asserts that all `42` trainable parameter tensors (`2,531,868` params) appear in **exactly one** of the four groups, while all `203,853,952` encoder parameters remain frozen:

```text
params: frozen=203,853,952 trainable=2,531,868
optimizer param groups:
  seq_decay      lr=1.0e-04 weight_decay=0.01 tensors= 14 params=1,868,032
      e.g. ['audio_proj.weight', 'audio_tf.self_attn.in_proj_weight', 'audio_tf.self_attn.out_proj.weight', 'audio_tf.linear1.weight']
  seq_no_decay   lr=1.0e-04 weight_decay=0.00 tensors= 20 params=7,169
      e.g. ['audio_proj.bias', 'audio_tf.self_attn.in_proj_bias', 'audio_tf.self_attn.out_proj.bias', 'audio_tf.linear1.bias']
  head_decay     lr=1.0e-03 weight_decay=0.01 tensors=  3 params=655,616
      e.g. ['gate.weight', 'head.0.weight', 'head.3.weight']
  head_no_decay  lr=1.0e-03 weight_decay=0.00 tensors=  5 params=1,051
      e.g. ['audio_lw.layer_weights', 'text_lw.layer_weights', 'gate.bias', 'head.0.bias']
```

### Learning Rates & Step-Level Cosine Schedule
- **Two learning rates (`--lr_seq 1e-4`, `--lr_head 1e-3`; `3e-4` / `3e-3` in v2):** Unlike fine-tuning a pretrained encoder (where `1e-5` prevents catastrophic forgetting), our sequence modules (`audio_proj`, 4-head `TransformerEncoderLayer`, `MaskedAttentionPool`, `text_proj`, `BiGRU`, `text_out_proj`, `MultiheadAttention`) are **randomly initialized from scratch** and see only `14–28` gradient steps per epoch on `55` training clips. At `1e-5`, they barely move in 5 epochs; `1e-4` to `3e-4` is standard for scratch Transformer/GRU blocks under AdamW. The `layer_weights` (13 scalars each, initialized at `0` so initial softmax gradients are scaled by $w_i(1-w_i) \approx 0.07$), 3-way fusion gate, and MLP head are compact and directly control the output scale, justifying a $10\times$ higher rate (`1e-3` to `3e-3`).
- **Schedule:** `LambdaLR` with `10%` linear warmup (`warmup_steps = max(1, round(0.1 * total_steps))`) followed by cosine decay to `0`, stepped **once per `optimizer.step()`**.

### Audio Augmentation Order, Normalization & Worker Seeding
1. **Exact pipeline order in `GrammarDataset.__getitem__`:**
   `ffmpeg` decode (16 kHz mono, truncated to `--max_audio_sec`) $\rightarrow$ *(train only)* random gain $g \sim \mathcal{U}(-6, +6)\text{ dB}$ ($x \leftarrow x \cdot 10^{g/20}$) $\rightarrow$ *(train only)* additive Gaussian noise at $\text{SNR} \sim \mathcal{U}(15, 30)\text{ dB}$ $\rightarrow$ per-utterance zero-mean / unit-variance normalization **before** batch zero-padding.
2. **Interaction between random gain and z-normalization:** Per-utterance zero-mean/unit-variance normalization (required by `wav2vec2-base`) is scale-invariant, so it algebraically cancels a pure multiplicative gain factor while **preserving the injected noise and exact drawn SNR** (since signal power is computed *after* gain, and both signal and noise are scaled equally by z-normalization). Gain is implemented in the exact spec order and documented inline.
3. **Multi-worker RNG (`--num_workers 2`) & reproducibility:** Augmentation draws use `torch.rand` / `torch.randn` (not global `numpy.random`, which duplicates draws across forked workers), and `DataLoader` receives a seeded `torch.Generator().manual_seed(args.seed)`. PyTorch deterministically seeds each spawned worker as `base_seed + worker_id`, giving non-overlapping draws across workers and bit-identical runs for a fixed `--seed`.

### Masking & Pretrained Encoder Subtle Traps Handled
- **`GrammarScorer.train()` override:** Calling `model.train()` in PyTorch recursively flips submodules to training mode, which would re-enable dropout inside frozen `wav2vec2` and `bert` and inject stochastic noise into supposedly frozen representations. Overriding `train()` forces `self.wav2vec.eval()` and `self.bert.eval()`.
- **`wav2vec2-base` group-norm & frame padding mask:** `facebook/wav2vec2-base` uses `GroupNorm` (`feat_extract_norm="group"`) in its first conv layer and was pretrained **without** an `attention_mask` (HuggingFace explicitly warns against passing `attention_mask` to group-norm wav2vec2 checkpoints). Instead, each waveform is z-normalized *before* zero-padding, and exact unpadded frame counts are obtained from `wav2vec._get_feat_extract_output_lengths(wav_lens)` to mask `TransformerEncoderLayer`, `MaskedAttentionPool` (`-inf` before `softmax`), and cross-modal `MultiheadAttention`.

---

## 5. Verification Evidence

Rather than trusting that code "runs without throwing", `sanity_checks.py` verifies **19 invariants** end-to-end (data split disjointness & reproducibility, truncation, z-norm stats, eval determinism, SNR accuracy within `0.01 dB`, timestamp alignment, `--num_workers 2` draw uniqueness & seed reproducibility, frozen encoder `.eval()` lock, 4-group optimizer partition, weight-decay exclusions, initial prediction range, 3-way gate sum-to-1, `_get_feat_extract_output_lengths` exactness, **garbage-padding invariance** across all trainable sequence/attention/pooling layers, gradient flow to all 42 trainable tensors and 0 frozen tensors, warmup+cosine monotonicity, and `scipy.stats.pearsonr` parity + constant-prediction `NaN` safety):

```text
[PASS] split disjoint & complete train=55 val=13
[PASS] split reproducible
[PASS] audio truncated to max_audio_sec len=320000
[PASS] normalized (mean~0, std~1) mean=1.22e-09 std=1.0000
[PASS] eval: no augmentation (deterministic)
[PASS] train: augmentation active (two reads differ) gain -0.04/-1.64 dB snr 26.5/21.0 dB
[PASS] noise SNR as drawn drawn=22.75 dB measured=22.74 dB
[PASS] transcript trimmed to max_audio_sec 47 of 47 words kept for 20 s
[PASS] num_workers=2: no repeated draws across workers 55 unique of 55
[PASS] same seed -> identical draws (reproducible)
[PASS] different seed -> different draws
[PASS] frozen encoders stay in eval() after model.train()
[PASS] encoders have requires_grad=False
[PASS] 4 optimizer groups, every trainable param in exactly one
[PASS] no decay on biases / LayerNorm / layer weights
[PASS] init prediction ~ label mean & in (1,5)
[PASS] gate weights sum to 1 over sources
[PASS] _get_feat_extract_output_lengths matches encoder
[PASS] padding invariance of all trainable layers (garbage padding): alone == batched (atol=1e-5)
[PASS] every trainable param gets a gradient
[PASS] frozen encoders get no gradient
[PASS] warmup linear then cosine decay
[PASS] Pearson/RMSE match scipy/numpy
[PASS] constant predictions -> NaN Pearson (no crash)
```

---

## 6. Training Runs & Validation Results

> **Statistical Note (`val n = 13`):** Because the entire labeled dataset has 68 clips, an 80/20 stratified split leaves **13 validation clips** (`[1.5, 2.0, 2.0, 2.5, 2.5, 3.0×5, 3.5, 4.0, 4.5]`). At $n = 13$, the 95% confidence interval on Pearson $r \approx 0.4$ spans roughly $\pm 0.45$, so small metric differences should be interpreted cautiously alongside training-loss convergence and comparison to the constant-mean baseline.

| Model / Run | Audio Cap | Epochs | Batch | `lr_seq` / `lr_head` | `clip_norm` | Loss (`w_l1`/`w_mse`) | Val Pearson ↑ | Val RMSE ↓ |
|---|---:|---:|---:|---|---:|---|---:|---:|
| **Predict-train-mean baseline** ($\hat{y} \equiv 2.845$) | — | — | — | — | — | — | `NaN` (0.0) | **0.7892** *(full-68 std: 0.795)* |
| **v1 (selected checkpoint)** (`logs/train_v1_smoke.log`) | 20 s | 1 | 4 | `1e-4` / `1e-3` | 1.0 | `1.0` / `1.0` | **0.3185** | **0.7882** |
| **v2 (multi-epoch run — stopped at time cutoff)** (`logs/train_v2.log`) | 30 s | 6 (cut) | 2 | `3e-4` / `3e-3` | 5.0 | `0.5` / `1.0` | — *(cut at deadline)* | — *(kept v1)* |

**Rationale for `v2` adjustments from `v1` diagnostics:**
1. In `v1`, pre-clip gradient norm averaged `7.91` (max `16.79`) against `--clip_norm 1.0`, acting as an implicit $8\text{–}17\times$ learning-rate reduction; relaxing `--clip_norm 5.0` lets informative gradients pass while still guarding spikes.
2. With only 55 training clips, `batch_size=4` gives just `14` optimizer steps/epoch; `batch_size=2` doubles updates to `28` steps/epoch (`168` total steps over 6 epochs) with `lr_seq=3e-4, lr_head=3e-3`.
3. `--max_audio_sec 30` cuts CPU wall-time ~2× per epoch so 6 full epochs complete in ~5–6 minutes on CPU.
4. `--w_l1 0.5 --w_mse 1.0` weights MSE higher to directly target validation RMSE.

### Exact `test.py` Reproduction Output

Running `python test.py --split val` and `python test.py --split test --out preds_test.csv` on the saved `checkpoint.pt` reproduces the stored validation metrics to full precision and writes predictions in the exact original CSV row order (`preds.csv` and `preds_test.csv`):

```text
$ python test.py --split val
loaded checkpoint.pt: epoch=1 seed=42 max_audio_sec=20.0 stored val metrics={'pearson': 0.3185307684694716, 'rmse': 0.788238568863482}
wrote preds.csv (13 rows, original file order)
val: Pearson=0.3185 RMSE=0.7882 (predict-train-mean baseline RMSE=0.7892) n=13

$ python test.py --split test --out preds_test.csv
loaded checkpoint.pt: epoch=1 seed=42 max_audio_sec=20.0 stored val metrics={'pearson': 0.3185307684694716, 'rmse': 0.788238568863482}
wrote preds_test.csv (32 rows, original file order)
test: no labels -> metrics skipped; pred range [2.72, 3.28]
```

---

## 7. Known Limitations & Future Work

### Known Limitations
1. **ASR grammar normalization & repetition loops:** Off-the-shelf Whisper language modeling tends to implicitly "auto-correct" spoken grammatical errors (e.g., smoothing subject-verb disagreement or dropped articles) in the transcript, partially masking grammatical signal in the BERT stream (making the audio + cross-modal prosody/hesitation stream genuinely complementary). On 3 noisy/paused clips (`audio_202`, `audio_364`, `audio_50`), Whisper also exhibited phrase-repetition loops on trailing silence, safely bounded by BERT's `max_text_len=256`.
2. **Small validation set (`n = 13`) & severe tail sparsity:** Only 2 training+val clips have scores $\le 1.5$ and 7 have scores $\ge 4.0$, limiting supervision in the tails.
3. **`wav2vec2-base` group-norm batch padding sensitivity:** Because `wav2vec2-base` normalizes across the full time axis in Conv1 (`GroupNorm`), zero-padding a short clip inside a longer batch slightly shifts its conv activations (`~1e-3` score difference vs. unpadded singleton inference), while all downstream trainable layers are strictly padding-invariant (`< 1e-5` under arbitrary garbage padding, verified in `sanity_checks.py`).
4. **macOS `spawn` DataLoader teardown / multi-loader contention:** With `persistent_workers=True` and `--num_workers 2` on macOS (`spawn`), keeping persistent worker pools open across both `train_loader` and `val_loader` simultaneously can contend on shared-memory / pipe teardown across multi-epoch runs (and emit benign multiprocessing teardown notices on exit); setting `num_workers=0` on the tiny 13-sample `val_loader` avoids dual worker pools while preserving `--num_workers 2` on `train_loader`.

### Future Work
1. **5-fold stratified cross-validation** across all 68 labeled clips (and fold-ensembling on `test.csv`) to eliminate single-split `n=13` variance.
2. **Verbatim / disfluency-preserving ASR** (e.g., Whisper prompted for verbatim disfluencies + word-level CTC timestamps or acoustic pronunciation-error features) so grammatical errors are not smoothed away before BERT.
3. **Cache frozen BERT hidden states** (text has no per-epoch waveform augmentation, unlike wav2vec2 which sees fresh random SNR noise every epoch) to save ~15% CPU time.
4. **Inverse-frequency sample weighting / ordinal regression loss** to improve calibration on rare `1.0–1.5` and `4.5–5.0` speakers.

---

## 8. AI Tool Usage & Interaction Sessions

Per the assignment instructions, full interaction logs and shareable links for all AI tools used during this assessment are provided below:
- **Claude Chat Session (Public Share Link):** https://claude.ai/share/6173176a-b82f-4f95-b21d-90b9878ad627
- **Antigravity Agent Session (Exported Transcript):** [`ai_sessions/antigravity_session.md`](ai_sessions/antigravity_session.md) — complete exported transcript of the Antigravity coding & verification session (dataset forensics, bug catches such as AAC-in-`.wav` and the `audio_160` split collision, architecture implementation, and verification checks).
