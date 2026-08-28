# Data

This project trains on **NSL-KDD**, the cleaned, de-duplicated successor to the
original KDD Cup 1999 dataset, still the most widely used academic benchmark
for network intrusion detection.

## You don't need to download anything manually

Running `python -m nids.train` (or `make train`) automatically downloads the
four canonical splits into `data/raw/` on first use and caches them there:

| File | Rows | Purpose |
|---|---|---|
| `KDDTrain+.txt` | 125,973 | Full training set |
| `KDDTrain+_20Percent.txt` | 25,192 | 20% subset, for fast iteration |
| `KDDTest+.txt` | 22,544 | Standard held-out test set |
| `KDDTest-21.txt` | 11,850 | Harder subset — attack subtypes never seen in training |

## Why two test sets?

`KDDTest-21` deliberately contains attack variants absent from the training
data. A model that scores near-perfectly on validation but collapses on
`KDDTest-21` has memorized known attack signatures rather than learned the
underlying pattern of an intrusion — this project's champion-model selection
is deliberately based on `KDDTest-21` performance for exactly this reason
(see `src/nids/train.py`).

## Schema

Each row has 41 raw features (protocol/service/flag, byte counts, error
rates, host-level statistics, ...) followed by a text attack label and a
numeric "difficulty" score. Column order is defined in `src/nids/columns.py`.

## Feeding your own traffic

The API and dashboard both accept partial records — any NSL-KDD column you
don't provide defaults to a sane value (0, or `"tcp"`/`"SF"` for
categoricals). If you have NetFlow/firewall logs, map them to this schema to
score them.
