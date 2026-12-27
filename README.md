# DLC Assignment 2 · Operation Night Shift (team NightShift)

Sanzhar Abzhappar, Amina Bukenova · Deep Learning in Cybersecurity, Astana IT University

Character-level CNN for phishing URLs (PhiUSIIL) and an LSTM for anomalous HDFS log blocks (Loghub HDFS_v1).

## 1. Setup

Python 3.10 or newer (tested with 3.13), CPU only.

    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## 2. Put the datasets here (not included)

    data/PhiUSIIL_Phishing_URL_Dataset.csv
    data/Event_traces.csv              # from HDFS_v1.zip, folder preprocessed
    data/anomaly_label.csv             # same folder
    data/HDFS.log_templates.csv        # same folder

## 3. Run order

Open Jupyter (`python -m notebook`) and run each notebook with Kernel → Restart Kernel and Run All Cells, in this order:

| Notebook | Task | Writes |
|---|---|---|
| 01_urls_baseline | 1: class comparison, domain split, TF-IDF baseline, format check | work/url_splits.csv, models/tfidf_baseline.joblib |
| 02_char_cnn | 2: character CNN, threshold, test table | models/cnn.pt, models/thresholds_urls.json |
| 03_redteam | 3: red-team URLs | redteam/redteam_urls.csv, redteam/redteam_urls_scored.csv |
| 04_hdfs_rnn | 4: HDFS sample, split, count baseline, LSTM, order test, examples | models/rnn.pt, models/count_baseline.joblib, models/thresholds_hdfs.json |
| 05_handover | 5: predict.py on both files, forecast, CISO brief | outputs/ |

Each notebook depends on the files written by the earlier ones. Notebooks 02 and 04 train a model in about 1–3 minutes on 2 CPU cores. All seeds are 42, so results repeat on the same computer; on other hardware the neural networks can give slightly different numbers. The report uses the team's own run.

## 4. Score new data

    python predict.py INPUT.csv OUTPUT.csv

INPUT.csv needs a column `url` (uses the CNN) or `events` (uses the LSTM; "E5 E22 E5" or "[E5,E22,E5]"). The output adds `score` (0 to 1) and `alert` (0 or 1, using the threshold chosen on validation).

    python predict.py redteam/redteam_urls.csv outputs/redteam_predictions.csv
    python predict.py outputs/hdfs_20_test_blocks.csv outputs/hdfs_20_test_blocks_predictions.csv

## 5. Files

- `dlc_a2.py`: model classes (CharCNN, LogRNN), encoders and scoring, shared by the notebooks and predict.py
- `models/`: CNN and LSTM checkpoints (with vocabulary, max length and threshold), both baselines, thresholds
- `redteam/`, `outputs/`: red-team URLs and the outputs of predict.py
- `report/`: the report PDF
- `work/`: intermediate files, recreated by the notebooks

Labels everywhere: 1 = phishing / anomaly, 0 = legitimate / normal. URLs are handled as strings only and were never opened.
