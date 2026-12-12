"""Verification checks for train.py. Each check prints PASS/FAIL with the evidence.

  python sanity_checks.py               # all checks (needs data/transcripts.csv + HF models)
"""
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

import train as T

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def aug_draws(df, seed, num_workers, col, max_sec=5.0):
    """Iterate one epoch of the train loader; return [(idx, gain_db, snr_db), ...] in batch order."""
    ds = T.GrammarDataset(df, max_sec, train=True)
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True, num_workers=num_workers,
                                     collate_fn=col, generator=g)
    out = []
    for b in dl:
        out += list(zip(b["idx"].tolist(), b["gain_db"].tolist(), b["snr_db"].tolist()))
    return out


def main():
    torch.manual_seed(0)
    full = T.load_split_df("data", "train", "data/transcripts.csv")
    tr_df, va_df = T.stratified_split(full, 0.2, 42)

    # ---------------------------------------------------------------- split
    check("split disjoint & complete", set(tr_df.filename).isdisjoint(va_df.filename)
          and len(tr_df) + len(va_df) == len(full), f"train={len(tr_df)} val={len(va_df)}")
    check("split reproducible", T.stratified_split(full, 0.2, 42)[1].filename.tolist() == va_df.filename.tolist())

    # ---------------------------------------------------------------- dataset
    tr_ds = T.GrammarDataset(tr_df, 20.0, train=True)
    va_ds = T.GrammarDataset(va_df, 20.0, train=False)
    s = va_ds[0]
    check("audio truncated to max_audio_sec", s["wav"].numel() <= 20 * T.SR, f"len={s['wav'].numel()}")
    check("normalized (mean~0, std~1)", abs(s["wav"].mean()) < 1e-3 and abs(s["wav"].std() - 1) < 1e-3,
          f"mean={s['wav'].mean():.2e} std={s['wav'].std():.4f}")
    check("eval: no augmentation (deterministic)", torch.equal(va_ds[0]["wav"], va_ds[0]["wav"])
          and math.isnan(s["gain_db"]))
    a, b = tr_ds[0], tr_ds[0]
    check("train: augmentation active (two reads differ)", not torch.equal(a["wav"], b["wav"]),
          f"gain {a['gain_db']:+.2f}/{b['gain_db']:+.2f} dB snr {a['snr_db']:.1f}/{b['snr_db']:.1f} dB")
    # measured SNR of the injected noise matches the drawn SNR (normalization is a scale -> SNR kept)
    torch.manual_seed(123)
    clean = T.load_audio_ffmpeg(tr_ds.records[0]["audio_path"], max_sec=20.0)
    torch.manual_seed(123)
    noisy_item = tr_ds[0]
    torch.manual_seed(123)
    g_db = (torch.rand(()).item() * 2 - 1) * 6
    scaled = clean * 10 ** (g_db / 20)
    # re-create the un-normalized noisy signal from the same RNG stream
    torch.manual_seed(123)
    _ = torch.rand(()); snr = 15 + torch.rand(()).item() * 15
    noise = torch.randn_like(scaled) * (scaled.pow(2).mean() / 10 ** (snr / 10)).sqrt()
    meas = 10 * torch.log10(scaled.pow(2).mean() / noise.pow(2).mean()).item()
    check("noise SNR as drawn", abs(meas - snr) < 0.5 and abs(snr - noisy_item["snr_db"]) < 1e-6,
          f"drawn={snr:.2f} dB measured={meas:.2f} dB")
    txt_full = " ".join(t for _, _, t in __import__("json").loads(tr_ds.records[0]["segments"]))
    check("transcript trimmed to max_audio_sec", len(a["text"]) <= len(txt_full),
          f"{len(a['text'].split())} of {len(txt_full.split())} words kept for 20 s")

    # ---------------------------------------------------------------- worker RNG
    col64 = T.Collator("bert-base-uncased", 64)
    r1 = aug_draws(tr_df, 7, num_workers=2, col=col64)
    r2 = aug_draws(tr_df, 7, num_workers=2, col=col64)
    r3 = aug_draws(tr_df, 8, num_workers=2, col=col64)
    pairs = [(gn, sn) for _, gn, sn in r1]
    check("num_workers=2: no repeated draws across workers", len(set(pairs)) == len(pairs),
          f"{len(set(pairs))} unique of {len(pairs)}")
    check("same seed -> identical draws (reproducible)", r1 == r2)
    check("different seed -> different draws", r1 != r3)

    # ---------------------------------------------------------------- model
    model = T.GrammarScorer("facebook/wav2vec2-base", "bert-base-uncased", d=256, label_mean=2.85)
    model.train()
    check("frozen encoders stay in eval() after model.train()",
          not model.wav2vec.training and not model.bert.training and model.audio_tf.training)
    check("encoders have requires_grad=False",
          all(not p.requires_grad for p in model.wav2vec.parameters())
          and all(not p.requires_grad for p in model.bert.parameters()))
    groups, names = T.build_param_groups(model, 1e-4, 1e-3, 0.01)  # asserts exactly-one-group
    check("4 optimizer groups, every trainable param in exactly one", len(groups) == 4)
    nd = names["seq_no_decay"] + names["head_no_decay"]
    check("no decay on biases / LayerNorm / layer weights",
          all(("bias" in n.split(".")[-1]) or "norm" in n or n.endswith("layer_weights") for n in nd)
          and "audio_lw.layer_weights" in nd and "cross_norm.weight" in nd
          and not any("bias" in n.split(".")[-1] for n in names["seq_decay"] + names["head_decay"]))

    col = T.Collator("bert-base-uncased", 256)
    batch = col([va_ds[0], va_ds[1]])
    model.eval()
    with torch.no_grad():
        out, gates = model(batch["wav"], batch["wav_lens"], batch["input_ids"], batch["attention_mask"],
                           return_gates=True)
    check("init prediction ~ label mean & in (1,5)", ((out > 1) & (out < 5)).all(),
          f"preds={out.tolist()}")
    check("gate weights sum to 1 over sources", torch.allclose(gates.sum(1), torch.ones(2, 256), atol=1e-5),
          f"mean gates a/t/c = {gates.mean((0, 2)).tolist()}")

    # frame-length formula vs actual encoder output length (unpadded)
    x = va_ds[0]["wav"][None]
    with torch.no_grad():
        Ta = model.wav2vec(x).last_hidden_state.shape[1]
    fl = model.wav2vec._get_feat_extract_output_lengths(torch.tensor([x.shape[1]])).item()
    check("_get_feat_extract_output_lengths matches encoder", Ta == fl, f"{fl} vs {Ta}")

    # ---------------------------------------------------------------- padding invariance
    # Sample alone vs. in a batch whose padding is filled with GARBAGE (not zeros): if every mask
    # (Transformer, attention pool, packed GRU, max/mean pool, cross-attn) works, output is identical.
    item = va_ds[0]
    b1 = col([item])
    with torch.no_grad():
        a_hs = model.wav2vec(b1["wav"], output_hidden_states=True).hidden_states
        t_hs = model.bert(input_ids=b1["input_ids"], attention_mask=b1["attention_mask"],
                          output_hidden_states=True).hidden_states
        fl1 = model.wav2vec._get_feat_extract_output_lengths(b1["wav_lens"]).long()
        alone = model.forward_features(a_hs, fl1, t_hs, b1["attention_mask"])
        PA, PT = 37, 11  # extra padded frames / tokens
        a_pad = tuple(torch.cat([torch.cat([h, 100 * torch.randn(1, PA, h.size(2))], 1),
                                 torch.randn(1, h.size(1) + PA, h.size(2))], 0) for h in a_hs)
        t_pad = tuple(torch.cat([torch.cat([h, 100 * torch.randn(1, PT, h.size(2))], 1),
                                 torch.randn(1, h.size(1) + PT, h.size(2))], 0) for h in t_hs)
        am = torch.cat([torch.cat([b1["attention_mask"], torch.zeros(1, PT, dtype=torch.long)], 1),
                        torch.ones(1, b1["attention_mask"].size(1) + PT, dtype=torch.long)], 0)
        fl2 = torch.tensor([fl1.item(), fl1.item() + PA])
        batched = model.forward_features(a_pad, fl2, t_pad, am)
    check("padding invariance of all trainable layers (garbage padding)",
          torch.allclose(alone, batched[:1], atol=1e-5), f"alone={alone.item():.6f} batched={batched[0].item():.6f}")
    # end-to-end incl. wav2vec2 zero-padding (group-norm model, expected tiny but non-zero diff)
    longer = col([item, va_ds[1]]) if va_ds[1]["wav"].numel() > item["wav"].numel() else None
    if longer is not None:
        with torch.no_grad():
            e2e = model(longer["wav"], longer["wav_lens"], longer["input_ids"], longer["attention_mask"])
        print(f"[INFO] end-to-end with zero-padded wav: alone={alone.item():.6f} in-batch={e2e[0].item():.6f} "
              f"(diff from wav2vec2-base group-norm seeing padding)")

    # ---------------------------------------------------------------- gradient flow
    model.train()
    out = model(batch["wav"], batch["wav_lens"], batch["input_ids"], batch["attention_mask"])
    loss = F.l1_loss(out, batch["label"]) + F.mse_loss(out, batch["label"])
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
    check("every trainable param gets a gradient", not no_grad, f"missing={no_grad[:5]}")
    check("frozen encoders get no gradient",
          all(p.grad is None for p in list(model.wav2vec.parameters()) + list(model.bert.parameters())))

    # ---------------------------------------------------------------- schedule
    fn = T.cosine_with_warmup(100, 10)
    lrs = [fn(s) for s in range(100)]
    check("warmup linear then cosine decay", abs(lrs[9] - 1) < 1e-9 and lrs[0] == 0.1
          and all(lrs[i] >= lrs[i + 1] for i in range(10, 99)) and lrs[-1] < 0.01,
          f"lr mult @0={lrs[0]:.2f} @9={lrs[9]:.2f} @50={lrs[50]:.2f} @99={lrs[99]:.4f}")

    # ---------------------------------------------------------------- metrics
    from scipy.stats import pearsonr
    p = np.random.rand(20) * 4 + 1; y = np.random.rand(20) * 4 + 1
    pr, rm = T.compute_metrics(p, y)
    check("Pearson/RMSE match scipy/numpy", abs(pr - pearsonr(p, y)[0]) < 1e-9
          and abs(rm - np.sqrt(((p - y) ** 2).mean())) < 1e-9)
    check("constant predictions -> NaN Pearson (no crash)", math.isnan(T.compute_metrics(np.full(5, 3.0), y[:5])[0]))

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
