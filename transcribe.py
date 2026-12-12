"""One-off ASR step: the dataset ships without transcripts, so we create them with
Whisper (openai/whisper-base.en) through the HF pipeline.

Clips are up to ~61 s but Whisper's window is 30 s, so we use chunk_length_s=30 (long-form
chunked decoding) and return_timestamps=True. The segment timestamps are saved so the
training Dataset can drop text that lies beyond --max_audio_sec (keeps text/audio aligned).

Output: data/transcripts.csv with columns
    filename, split, duration, n_words, text, segments  (segments = JSON [[start, end, text], ...])
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from transformers import pipeline

SR = 16000


def load_audio_ffmpeg(path, sr=SR, max_sec=None):
    """Decode any container/codec (PCM wav, AAC-in-.wav, stereo, 8-48 kHz) -> mono float32 @ 16 kHz."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path]
    if max_sec is not None:
        cmd += ["-t", str(max_sec)]
    cmd += ["-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--model", default="openai/whisper-base.en")
    ap.add_argument("--out", default="data/transcripts.csv")
    args = ap.parse_args()

    torch.manual_seed(0)
    asr = pipeline("automatic-speech-recognition", model=args.model,
                   chunk_length_s=30, device="cpu")

    rows = []
    for split in ["train", "test"]:
        df = pd.read_csv(os.path.join(args.data_dir, "csvs", f"{split}.csv"))
        for fn in df["filename"]:
            t0 = time.time()
            wav = load_audio_ffmpeg(os.path.join(args.data_dir, "audios", split, f"{fn}.wav"))
            dur = len(wav) / SR
            out = asr({"raw": wav, "sampling_rate": SR}, return_timestamps=True)
            segs = []
            for ch in out.get("chunks", []):
                s, e = ch["timestamp"]
                s = float(s) if s is not None else 0.0
                e = float(e) if e is not None else dur   # last chunk end can be None
                segs.append([round(s, 2), round(e, 2), ch["text"].strip()])
            text = out["text"].strip()
            n_words = len(text.split())
            rows.append(dict(filename=fn, split=split, duration=round(dur, 2), n_words=n_words,
                             text=text, segments=json.dumps(segs)))
            # verification: words vs duration (~2-3 words/s expected for speech; 60 s -> ~150 words)
            print(f"{split:5s} {fn:14s} dur={dur:5.1f}s words={n_words:4d} "
                  f"wps={n_words / max(dur, 1e-6):.2f} segs={len(segs):3d} "
                  f"last_seg_end={segs[-1][1] if segs else 0:.1f} ({time.time() - t0:.1f}s)", flush=True)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out, index=False)
    print(f"\nWrote {args.out} ({len(out_df)} rows)")
    print(out_df[["duration", "n_words"]].describe())
    print("corr(duration, n_words) =", round(out_df["duration"].corr(out_df["n_words"]), 3))
    print("clips with < 1 word/s (suspicious):", out_df.loc[out_df.n_words / out_df.duration < 1, "filename"].tolist())


if __name__ == "__main__":
    main()
