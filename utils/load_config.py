"""Read experiment settings from YAML."""

import os
import yaml


def load_yaml(config_path):
    """Read and parse a YAML configuration file."""
    filepath = os.path.join(os.getcwd(), config_path)
    with open(filepath, 'r', encoding='UTF-8') as f:
        configs = yaml.load(f, Loader=yaml.FullLoader)
    return configs
