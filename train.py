"""Spoken grammar scoring (1-5) from audio + transcript.

Single-file training script: data pipeline, model, optimizer/scheduler, train/eval loop, checkpoint.

Model:
  audio: frozen wav2vec2-base -> softmax-weighted sum of 13 hidden layers -> Linear(d)
         -> 1 TransformerEncoderLayer (4 heads, key padding mask) -> masked attention pool => a
  text:  frozen bert-base     -> softmax-weighted sum of 13 hidden layers -> Linear(d)
         -> packed BiGRU -> [masked mean || masked max] -> Linear(d) => t
  cross: text tokens (Q) attend to audio frames (K,V; audio key padding mask)
         -> residual + LayerNorm -> masked mean over text tokens => c
  fusion: Linear(3d->3d) -> view(B,3,d) -> softmax over the 3 sources -> weighted sum
  head:  MLP -> 1 + 4*sigmoid(x)   (keeps predictions strictly inside (1, 5), smooth gradients,
         no hard clamp during training)

Usage (smoke test):
  python train.py --max_audio_sec 20 --epochs 1 --batch_size 4
"""
import argparse
import json
import math
import os
import random
import subprocess
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset, get_worker_info
from transformers import BertModel, BertTokenizerFast, Wav2Vec2Model
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()  # silence benign base-checkpoint LOAD REPORT tables

SR = 16000


# ----------------------------------------------------------------------------- data
def load_audio_ffmpeg(path, sr=SR, max_sec=None):
    """Decode with ffmpeg -> mono float32 @ 16 kHz, truncated to the first max_sec seconds.

    The dataset is NOT uniformly 16 kHz mono PCM: it mixes 8/16/22.05/44.1/48 kHz, some stereo,
    and 25 files are AAC (MP4) with a .wav extension. ffmpeg handles all of them.
    """
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path]
    if max_sec is not None:
        cmd += ["-t", str(max_sec)]
    cmd += ["-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return torch.from_numpy(np.frombuffer(out, dtype=np.float32).copy())


def load_split_df(data_dir, split, transcripts_csv):
    """Read csvs/{split}.csv (original file order preserved) and attach transcripts."""
    df = pd.read_csv(os.path.join(data_dir, "csvs", f"{split}.csv"))
    if "label" not in df.columns:
        df["label"] = np.nan  # test.csv has no labels
    tr = pd.read_csv(transcripts_csv)
    # filenames are only unique WITHIN a split (e.g. audio_160 exists in train AND test as
    # different recordings) -> select this split's transcripts before merging.
    tr = tr[tr["split"] == split][["filename", "segments"]]
    df = df.merge(tr, on="filename", how="left", validate="one_to_one")
    missing = df["segments"].isna().sum()
    if missing:
        raise ValueError(f"{missing} files in {split}.csv have no transcript; run transcribe.py")
    df["audio_path"] = [os.path.join(data_dir, "audios", split, f"{f}.wav") for f in df["filename"]]
    return df.reset_index(drop=True)


def stratified_split(df, val_frac, seed):
    """80/20 split stratified by the label rounded half-up to the nearest integer."""
    rng = np.random.RandomState(seed)
    strata = np.floor(df["label"].values + 0.5).astype(int)  # 2.5 -> 3 (Python round() would give 2)
    val_idx = []
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        rng.shuffle(idx)
        n_val = int(round(val_frac * len(idx)))  # stratum of size 1 -> 0 val samples
        val_idx.extend(idx[:n_val].tolist())
    val_mask = np.zeros(len(df), dtype=bool)
    val_mask[val_idx] = True
    return df[~val_mask].reset_index(drop=True), df[val_mask].reset_index(drop=True)


class GrammarDataset(Dataset):
    """Reads each wav from disk on request. Picklable (plain python records only) so it works
    with macOS 'spawn' DataLoader workers."""

    def __init__(self, df, max_audio_sec, train, debug_aug=False):
        self.records = df[["filename", "audio_path", "label", "segments"]].to_dict("records")
        self.max_audio_sec = max_audio_sec
        self.train = train
        self.debug_aug = debug_aug

    def __len__(self):
        return len(self.records)

    def _text(self, segments_json):
        # Keep only transcript segments that START before max_audio_sec so the text covers the
        # same speech as the truncated audio.
        segs = json.loads(segments_json)
        return " ".join(t for s, e, t in segs if s < self.max_audio_sec).strip()

    def __getitem__(self, idx):
        r = self.records[idx]
        # 1) decode + resample to 16 kHz mono + truncate to the first max_audio_sec seconds
        wav = load_audio_ffmpeg(r["audio_path"], max_sec=self.max_audio_sec)

        # 2) train-only augmentation. torch.rand/randn use the per-worker torch RNG, which the
        #    DataLoader seeds as base_seed + worker_id (base_seed drawn from the seeded
        #    torch.Generator passed to the DataLoader) -> no repeated draws across workers,
        #    and a fixed --seed reproduces the run.
        gain_db = snr_db = float("nan")  # returned for verification; NaN = no augmentation
        if self.train:
            gain_db = (torch.rand(()).item() * 2.0 - 1.0) * 6.0          # U(-6, +6) dB
            wav = wav * (10.0 ** (gain_db / 20.0))
            snr_db = 15.0 + torch.rand(()).item() * 15.0                  # U(15, 30) dB
            sig_power = wav.pow(2).mean().clamp_min(1e-10)
            noise_power = sig_power / (10.0 ** (snr_db / 10.0))
            wav = wav + torch.randn_like(wav) * noise_power.sqrt()
            if self.debug_aug:
                wi = get_worker_info()
                wid = wi.id if wi is not None else -1
                print(f"[aug] worker={wid} idx={idx} file={r['filename']} "
                      f"gain_db={gain_db:+.4f} snr_db={snr_db:.4f}", flush=True)

        # 3) per-utterance zero-mean / unit-variance normalization (what wav2vec2 expects).
        #    Done BEFORE padding so padded zeros don't bias the statistics.
        #    NOTE: this normalization cancels the random gain (a pure scale factor), but the
        #    added noise (i.e. the SNR) survives it. Gain is kept because the spec requires it;
        #    it would only matter if the normalization were removed or made non-per-utterance.
        wav = (wav - wav.mean()) / (wav.std() + 1e-7)

        return {"wav": wav, "text": self._text(r["segments"]), "label": float(r["label"]),
                "filename": r["filename"], "idx": idx, "gain_db": gain_db, "snr_db": snr_db}


class Collator:
    """Top-level class (picklable). Zero-pads waveforms, tokenizes text with padding."""

    def __init__(self, text_model, max_text_len):
        self.tok = BertTokenizerFast.from_pretrained(text_model)
        self.max_text_len = max_text_len

    def __call__(self, batch):
        lens = torch.tensor([b["wav"].numel() for b in batch], dtype=torch.long)
        wavs = torch.zeros(len(batch), int(lens.max()))
        for i, b in enumerate(batch):
            wavs[i, : b["wav"].numel()] = b["wav"]
        enc = self.tok([b["text"] for b in batch], padding=True, truncation=True,
                       max_length=self.max_text_len, return_tensors="pt")
        return {"wav": wavs, "wav_lens": lens,
                "input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                "label": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
                "filename": [b["filename"] for b in batch],
                "idx": torch.tensor([b["idx"] for b in batch]),
                "gain_db": torch.tensor([b["gain_db"] for b in batch], dtype=torch.float64),
                "snr_db": torch.tensor([b["snr_db"] for b in batch], dtype=torch.float64)}


# ----------------------------------------------------------------------------- model
class LayerWeightedSum(nn.Module):
    """Learnable softmax-weighted sum over encoder hidden layers (one scalar per layer)."""

    def __init__(self, n_layers):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))  # uniform at init

    def forward(self, hidden_states):
        assert len(hidden_states) == self.layer_weights.numel()
        w = torch.softmax(self.layer_weights, dim=0)
        out = 0.0
        for i, h in enumerate(hidden_states):  # loop instead of stack: avoids an L x B x T x H copy
            out = out + w[i] * h
        return out


class MaskedAttentionPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x, pad_mask):  # x: (B,T,d), pad_mask: (B,T) True = pad
        s = self.score(x).squeeze(-1).masked_fill(pad_mask, float("-inf"))
        w = torch.softmax(s, dim=1)
        return torch.bmm(w.unsqueeze(1), x).squeeze(1)


def masked_mean(x, pad_mask):
    valid = (~pad_mask).unsqueeze(-1).to(x.dtype)
    return (x * valid).sum(1) / valid.sum(1).clamp_min(1.0)


def masked_max(x, pad_mask):
    return x.masked_fill(pad_mask.unsqueeze(-1), float("-inf")).max(dim=1).values


class GrammarScorer(nn.Module):
    def __init__(self, audio_model, text_model, d=256, n_heads=4, dropout=0.1, label_mean=2.85):
        super().__init__()
        # frozen pretrained encoders
        self.wav2vec = Wav2Vec2Model.from_pretrained(audio_model)
        self.bert = BertModel.from_pretrained(text_model)
        for p in list(self.wav2vec.parameters()) + list(self.bert.parameters()):
            p.requires_grad = False
        n_a = self.wav2vec.config.num_hidden_layers + 1  # + CNN/feature-projection output = 13
        n_t = self.bert.config.num_hidden_layers + 1     # + embedding output = 13
        H_a, H_t = self.wav2vec.config.hidden_size, self.bert.config.hidden_size

        # audio stream
        self.audio_lw = LayerWeightedSum(n_a)
        self.audio_proj = nn.Linear(H_a, d)
        self.audio_tf = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=4 * d,
                                                   dropout=dropout, batch_first=True)
        self.audio_pool = MaskedAttentionPool(d)

        # text stream
        self.text_lw = LayerWeightedSum(n_t)
        self.text_proj = nn.Linear(H_t, d)
        self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)  # 2 x d/2 = d
        self.text_out_proj = nn.Linear(2 * d, d)

        # cross-modal attention
        self.cross_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        self.cross_drop = nn.Dropout(dropout)

        # fusion gate + head
        self.gate = nn.Linear(3 * d, 3 * d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
        # start predictions at the training label mean: 1 + 4*sigmoid(b) = mean
        p = (label_mean - 1.0) / 4.0
        nn.init.constant_(self.head[-1].bias, math.log(p / (1.0 - p)))
        self.d = d

    def train(self, mode=True):
        # Keep the frozen encoders in eval() (dropout off) even when the model trains.
        super().train(mode)
        self.wav2vec.eval()
        self.bert.eval()
        return self

    def forward(self, wav, wav_lens, input_ids, attention_mask, return_gates=False):
        # ---- frozen encoders (no graph). wav2vec2-base uses group-norm feature extraction:
        #      pass NO attention_mask, just zero-padded input (HF recommendation for this checkpoint).
        with torch.no_grad():
            a_hs = self.wav2vec(wav, output_hidden_states=True).hidden_states   # 13 x (B,Ta,768)
            t_hs = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                             output_hidden_states=True).hidden_states            # 13 x (B,Tt,768)
        frame_lens = self.wav2vec._get_feat_extract_output_lengths(wav_lens).long()
        return self.forward_features(a_hs, frame_lens, t_hs, attention_mask, return_gates)

    def forward_features(self, a_hs, frame_lens, t_hs, attention_mask, return_gates=False):
        """Trainable part. Split out so padding invariance can be tested on hidden states."""
        # ---- audio stream (layer sum OUTSIDE no_grad -> layer weights get gradients)
        xa = self.audio_proj(self.audio_lw(a_hs))
        Ta = xa.size(1)
        frame_lens = frame_lens.clamp(max=Ta)
        a_pad = torch.arange(Ta, device=xa.device)[None, :] >= frame_lens[:, None]  # True = pad
        xa = self.audio_tf(xa, src_key_padding_mask=a_pad)
        a = self.audio_pool(xa, a_pad)

        # ---- text stream
        xt = self.text_proj(self.text_lw(t_hs))
        Tt = xt.size(1)
        t_lens = attention_mask.sum(1)
        t_pad = attention_mask == 0  # True = pad
        packed = pack_padded_sequence(xt, t_lens.cpu(), batch_first=True, enforce_sorted=False)
        yt, _ = self.gru(packed)
        yt, _ = pad_packed_sequence(yt, batch_first=True, total_length=Tt)
        t = self.text_out_proj(torch.cat([masked_mean(yt, t_pad), masked_max(yt, t_pad)], dim=-1))

        # ---- cross-modal: text queries, audio keys/values
        ca, _ = self.cross_attn(query=yt, key=xa, value=xa, key_padding_mask=a_pad,
                                need_weights=False)
        z = self.cross_norm(yt + self.cross_drop(ca))
        c = masked_mean(z, t_pad)

        # ---- three-way gated fusion (softmax across sources, per dimension)
        B = a.size(0)
        gates = torch.softmax(self.gate(torch.cat([a, t, c], dim=-1)).view(B, 3, self.d), dim=1)
        assert torch.allclose(gates.sum(1), torch.ones_like(gates[:, 0]), atol=1e-5)
        fused = (gates * torch.stack([a, t, c], dim=1)).sum(1)

        # ---- head: 1 + 4*sigmoid keeps outputs in (1, 5)
        score = 1.0 + 4.0 * torch.sigmoid(self.head(fused).squeeze(-1))
        return (score, gates) if return_gates else score


# ----------------------------------------------------------------------------- optim
HEAD_PREFIXES = ("audio_lw.", "text_lw.", "gate.", "head.")


def build_param_groups(model, lr_seq, lr_head, weight_decay):
    norm_param_ids = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm)
                      for p in m.parameters()}
    groups = {k: [] for k in ["seq_decay", "seq_no_decay", "head_decay", "head_no_decay"]}
    names = {k: [] for k in groups}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = n.startswith(HEAD_PREFIXES)
        no_decay = ("bias" in n.split(".")[-1]          # .bias, GRU bias_ih/hh, MHA in_proj_bias
                    or id(p) in norm_param_ids          # LayerNorm weight & bias
                    or n.endswith("layer_weights"))     # softmax layer-weight scalars
        k = ("head" if is_head else "seq") + ("_no_decay" if no_decay else "_decay")
        groups[k].append(p)
        names[k].append(n)

    # every trainable param must be in exactly one group
    all_ids = [id(p) for g in groups.values() for p in g]
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert len(all_ids) == len(set(all_ids)), "param in more than one group"
    assert set(all_ids) == trainable_ids, "trainable param missing from optimizer groups"

    lr = {"seq": lr_seq, "head": lr_head}
    param_groups = [{"params": groups[k], "lr": lr[k.split("_")[0]],
                     "weight_decay": weight_decay if k.endswith("_decay") and "no_decay" not in k else 0.0,
                     "name": k} for k in groups]
    return param_groups, names


def cosine_with_warmup(total_steps, warmup_steps):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step + 1 - warmup_steps) / max(1, total_steps - warmup_steps + 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return fn


# ----------------------------------------------------------------------------- metrics / eval
def compute_metrics(preds, labels):
    preds, labels = np.asarray(preds, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((preds - labels) ** 2)))
    if preds.std() < 1e-12 or labels.std() < 1e-12:
        pearson = float("nan")  # undefined for constant predictions/labels
    else:
        pearson = float(np.corrcoef(preds, labels)[0, 1])
    return pearson, rmse


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, labels, files, idxs = [], [], [], []
    for b in loader:
        out = model(b["wav"].to(device), b["wav_lens"].to(device),
                    b["input_ids"].to(device), b["attention_mask"].to(device))
        preds.extend(out.cpu().tolist())
        labels.extend(b["label"].tolist())
        files.extend(b["filename"])
        idxs.extend(b["idx"].tolist())
    return preds, labels, files, idxs


def count_params(model):
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return frozen, trainable


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(ds, collator, batch_size, shuffle, num_workers, generator=None):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=collator, generator=generator,
                      persistent_workers=num_workers > 0)


# ----------------------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--transcripts",
                    default="data/transcripts.csv" if os.path.exists("data/transcripts.csv") else "transcripts.csv")
    ap.add_argument("--audio_model", default="facebook/wav2vec2-base")
    ap.add_argument("--text_model", default="bert-base-uncased")
    ap.add_argument("--max_audio_sec", type=float, default=60.0)
    ap.add_argument("--max_text_len", type=int, default=256)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=4)
    # Loss weights. MSE matches the RMSE metric and punishes large misses (rare 1.0 / 5.0 labels);
    # L1 keeps a constant-size gradient for small errors (most errors are < 1 point, where the MSE
    # gradient shrinks) and is robust to label noise. Equal weights = no prior preference.
    ap.add_argument("--w_l1", type=float, default=1.0)
    ap.add_argument("--w_mse", type=float, default=1.0)
    # LRs. Sequence layers (projections, Transformer, GRU, cross-attn) are randomly initialised,
    # not pretrained, so 1e-5 barely moves them in a few epochs over 55 clips (~14 steps/epoch);
    # 1e-4 is the usual Transformer/AdamW rate. Layer-weight scalars, gate and head are small,
    # directly shape the output, and need to move quickly from their init -> 1e-3.
    ap.add_argument("--lr_seq", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--clip_norm", type=float, default=1.0)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--ckpt", default="checkpoint.pt")
    ap.add_argument("--debug_aug", action="store_true", help="log (worker_id, idx, gain, snr)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    full = load_split_df(args.data_dir, "train", args.transcripts)
    train_df, val_df = stratified_split(full, args.val_frac, args.seed)
    label_mean = float(train_df["label"].mean())
    print(f"train={len(train_df)} val={len(val_df)} | train label mean={label_mean:.3f} "
          f"| val labels={sorted(val_df['label'].tolist())}")

    collator = Collator(args.text_model, args.max_text_len)
    g = torch.Generator().manual_seed(args.seed)
    train_ds = GrammarDataset(train_df, args.max_audio_sec, train=True, debug_aug=args.debug_aug)
    val_ds = GrammarDataset(val_df, args.max_audio_sec, train=False)
    train_loader = make_loader(train_ds, collator, args.batch_size, True, args.num_workers, g)
    # Use num_workers=0 for the 13-clip val split so macOS 'spawn' doesn't open a second worker pool
    # alongside train_loader's persistent workers.
    val_loader = make_loader(val_ds, collator, args.batch_size, False, 0)

    model = GrammarScorer(args.audio_model, args.text_model, d=args.d_model,
                          label_mean=label_mean).to(device)
    frozen, trainable = count_params(model)
    print(f"params: frozen={frozen:,} trainable={trainable:,}")

    param_groups, group_names = build_param_groups(model, args.lr_seq, args.lr_head, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups)
    print("optimizer param groups:")
    for pg in optimizer.param_groups:
        n = sum(p.numel() for p in pg["params"])
        print(f"  {pg['name']:14s} lr={pg['lr']:.1e} weight_decay={pg['weight_decay']:.2f} "
              f"tensors={len(pg['params']):3d} params={n:,}")
        print(f"      e.g. {group_names[pg['name']][:4]}")

    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(round(args.warmup_ratio * total_steps)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_with_warmup(total_steps, warmup_steps))
    print(f"steps/epoch={steps_per_epoch} total_steps={total_steps} warmup_steps={warmup_steps}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        sum_l1 = sum_mse = sum_tot = 0.0
        n_seen = 0
        grad_norms = []
        for bi, b in enumerate(train_loader):
            y = b["label"].to(device)
            pred = model(b["wav"].to(device), b["wav_lens"].to(device),
                         b["input_ids"].to(device), b["attention_mask"].to(device))
            l1 = F.l1_loss(pred, y)
            mse = F.mse_loss(pred, y)
            loss = args.w_l1 * l1 + args.w_mse * mse

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(trainable_params, args.clip_norm)  # pre-clip norm
            cur_lr_seq = optimizer.param_groups[0]["lr"]
            cur_lr_head = optimizer.param_groups[2]["lr"]
            optimizer.step()
            scheduler.step()  # once per optimizer step
            step += 1

            bs = y.numel()
            sum_l1 += l1.item() * bs
            sum_mse += mse.item() * bs
            sum_tot += loss.item() * bs
            n_seen += bs
            grad_norms.append(gn.item())
            if (bi + 1) % args.log_every == 0 or bi == 0:
                print(f"  ep{epoch} step {bi + 1}/{steps_per_epoch} loss={loss.item():.4f} "
                      f"l1={l1.item():.4f} mse={mse.item():.4f} grad_norm={gn.item():.3f} "
                      f"lr_seq={cur_lr_seq:.2e} lr_head={cur_lr_head:.2e} ({time.time() - t0:.0f}s)",
                      flush=True)

        preds, labels, _, _ = predict(model, val_loader, device)
        pearson, rmse = compute_metrics(preds, labels)
        print(f"epoch {epoch}/{args.epochs} | train L1={sum_l1 / n_seen:.4f} MSE={sum_mse / n_seen:.4f} "
              f"total={sum_tot / n_seen:.4f} | grad_norm mean={np.mean(grad_norms):.3f} "
              f"max={np.max(grad_norms):.3f} | val Pearson={pearson:.4f} RMSE={rmse:.4f} "
              f"| pred range [{min(preds):.2f}, {max(preds):.2f}] | {time.time() - t0:.0f}s", flush=True)

        # checkpoint: trainable params only (frozen encoders are reloaded from HF)
        trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
        ckpt = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_names},
                "args": vars(args), "seed": args.seed, "epoch": epoch, "label_mean": label_mean,
                "train_files": train_df["filename"].tolist(), "val_files": val_df["filename"].tolist(),
                "val_metrics": {"pearson": pearson, "rmse": rmse}}
        torch.save(ckpt, args.ckpt)
        print(f"saved checkpoint -> {args.ckpt} ({len(ckpt['model'])} tensors)")


if __name__ == "__main__":
    main()
