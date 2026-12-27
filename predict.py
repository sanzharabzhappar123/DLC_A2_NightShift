"""Score new URLs or HDFS log blocks with the saved detectors.

Usage:
    python predict.py INPUT.csv OUTPUT.csv [--models models]

INPUT.csv needs a column `url` (phishing CNN) or `events` (HDFS LSTM).
Events may be written as "E5 E22 E5" or "[E5,E22,E5]".
OUTPUT.csv contains the same rows plus `score` (0 to 1) and `alert` (0 or 1),
where alert = score >= the threshold chosen on the validation split.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from dlc_a2 import CharCNN, LogRNN, encode_events, encode_urls, parse_events, predict_scores


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--models", default="models")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    torch.set_num_threads(2)
    if "url" in df.columns:
        ckpt = load(Path(args.models) / "cnn.pt")
        model = CharCNN(len(ckpt["vocab"]) + 2)
        model.load_state_dict(ckpt["state_dict"])
        x = encode_urls(df["url"].astype(str).tolist(), ckpt["vocab"], ckpt["max_len"])
        scores = predict_scores(model, x)
        kind = "URL (char CNN)"
    elif "events" in df.columns:
        ckpt = load(Path(args.models) / "rnn.pt")
        model = LogRNN(len(ckpt["vocab"]) + 2)
        model.load_state_dict(ckpt["state_dict"])
        x, lengths = encode_events([parse_events(s) for s in df["events"]], ckpt["vocab"], ckpt["max_len"])
        scores = predict_scores(model, x, lengths)
        kind = "HDFS block (LSTM)"
    else:
        raise SystemExit("Input needs a column named 'url' or 'events'.")

    df["score"] = scores.round(6)
    df["alert"] = (scores >= ckpt["threshold"]).astype(int)
    df.to_csv(args.output, index=False)
    print(f"{kind}: scored {len(df)} rows, threshold {ckpt['threshold']:.4f}, "
          f"alerts {int(df['alert'].sum())} -> {args.output}")


if __name__ == "__main__":
    main()
