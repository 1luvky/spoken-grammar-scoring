"""Inference: load checkpoint, print Pearson/RMSE, write preds.csv in the original file order.

  python test.py --ckpt checkpoint.pt --split val    # held-out val split (labels -> metrics)
  python test.py --ckpt checkpoint.pt --split test   # test.csv has no labels -> preds only

Model/data code is imported from train.py so training and inference share one definition
(no risk of the two copies drifting apart).
"""
import argparse

import numpy as np
import pandas as pd
import torch

from train import Collator, GrammarDataset, GrammarScorer, compute_metrics, load_split_df, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoint.pt")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--out", default="preds.csv")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = ckpt["args"]
    print(f"loaded {args.ckpt}: epoch={ckpt['epoch']} seed={ckpt['seed']} "
          f"max_audio_sec={targs['max_audio_sec']} stored val metrics={ckpt['val_metrics']}")

    if args.split == "val":
        df = load_split_df(targs["data_dir"], "train", targs["transcripts"])  # train.csv order
        df = df[df["filename"].isin(set(ckpt["val_files"]))].reset_index(drop=True)
        assert len(df) == len(ckpt["val_files"])
    else:
        df = load_split_df(targs["data_dir"], "test", targs["transcripts"])   # test.csv order

    ds = GrammarDataset(df, targs["max_audio_sec"], train=False)  # no augmentation
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                         num_workers=args.num_workers,
                                         collate_fn=Collator(targs["text_model"], targs["max_text_len"]))

    device = torch.device(args.device)
    model = GrammarScorer(targs["audio_model"], targs["text_model"], d=targs["d_model"],
                          label_mean=ckpt["label_mean"])
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    # only the frozen encoders (reloaded from HF) may be missing from the checkpoint
    assert not unexpected, unexpected
    assert all(k.startswith(("wav2vec.", "bert.")) for k in missing), [k for k in missing if not k.startswith(("wav2vec.", "bert."))]
    model.to(device).eval()

    preds, labels, files, idxs = predict(model, loader, device)
    order = np.argsort(idxs)  # dataset index == original file order
    ord_preds = np.array(preds, dtype=np.float64)[order]
    ord_labels = np.array(labels, dtype=np.float64)[order]
    out = pd.DataFrame({"filename": np.array(files)[order],
                        "true_score": ord_labels,
                        "pred_score": np.round(ord_preds, 4)})
    assert out["filename"].tolist() == df["filename"].tolist(), "order mismatch"
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(out)} rows, original file order)")

    if out["true_score"].notna().all():
        pearson, rmse = compute_metrics(ord_preds, ord_labels)
        base = float(np.sqrt(((out["true_score"] - ckpt["label_mean"]) ** 2).mean()))
        print(f"{args.split}: Pearson={pearson:.4f} RMSE={rmse:.4f} "
              f"(predict-train-mean baseline RMSE={base:.4f}) n={len(out)}")
    else:
        print(f"{args.split}: no labels -> metrics skipped; pred range "
              f"[{out.pred_score.min():.2f}, {out.pred_score.max():.2f}]")


if __name__ == "__main__":
    main()
