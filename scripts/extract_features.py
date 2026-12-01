"""Usage: python scripts/extract_features.py --config configs/fashion_mnist.yaml"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config
from src.features import build_feature_cache

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    build_feature_cache(load_config(args.config), force=args.force)
