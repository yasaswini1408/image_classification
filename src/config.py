"""Load experiment configuration from a YAML file."""
import yaml


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)
