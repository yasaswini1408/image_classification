"""Tiny CSV helpers so experiments are RESUMABLE: every finished run is appended
immediately; on restart we skip anything already in the file."""
import csv
import os

FIELDS = ["dataset", "setup", "n_qubits", "classes", "method", "seed", "head", "n_layers",
          "epochs", "batch_size", "lr_classical", "lr_circuit", "val_acc", "test_acc", "macro_f1", "precision", "recall", "n_params",
          "in_dim", "circuit_depth", "train_secs", "infer_secs"]
KEY = ("dataset", "setup", "method", "seed")


def load_done(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {tuple(str(r[k]) for k in KEY) for r in csv.DictReader(f)}


def make_key(dataset, setup, method, seed):
    return (str(dataset), str(setup), str(method), str(seed))


def append_row(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})
