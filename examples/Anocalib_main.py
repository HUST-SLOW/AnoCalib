"""Run AnoCalib with a YAML configuration and command-line overrides."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.anocalib import AnoCalib
from utils.load_config import load_yaml

import warnings
warnings.filterwarnings("ignore")


def get_args():
    """Parse the experiment configuration path and optional overrides."""
    parser = argparse.ArgumentParser(description='AnoCalib')
    parser.add_argument('--config', type=str, default='./configs/clipbase_mvtec.yaml', help='config file path')
    parser.add_argument('--data_path', type=str, default=None, help='dataset path')
    parser.add_argument('--dataset_name', type=str, default=None, help='dataset name')
    parser.add_argument('--class_name', type=str, default=None, help='category')
    parser.add_argument('--device', type=int, default=None, help='gpu id')
    parser.add_argument('--output_dir', type=str, default=None, help='save results path')
    parser.add_argument('--prompt_path', type=str, default=None, help='path of the text-prompt features (.pt)')
    parser.add_argument('--dtd_path', type=str, default=None, help='DTD images path used for pseudo-anomaly synthesis')
    parser.add_argument('--vis', type=str, default=None, help='visualization')
    parser.add_argument('--seed', type=int, default=None, help='random seed')
    args = parser.parse_args()
    return args


def load_args(cfg, args):
    """Apply explicit command-line overrides and check the dataset path."""
    if args.data_path is not None:
        cfg['datasets']['data_path'] = args.data_path
    assert os.path.exists(cfg['datasets']['data_path']), f"The dataset path {cfg['datasets']['data_path']} does not exist."
    if args.dataset_name is not None:
        cfg['datasets']['dataset_name'] = args.dataset_name
    if args.class_name is not None:
        cfg['datasets']['class_name'] = args.class_name
    if args.device is not None:
        cfg['testing']['device'] = args.device
    if args.output_dir is not None:
        cfg['testing']['output_dir'] = args.output_dir
    if args.prompt_path is not None:
        cfg['models']['prompt_path'] = args.prompt_path
    if args.dtd_path is not None:
        cfg['datasets']['dtd_path'] = args.dtd_path
    if args.vis is not None:
        if args.vis.lower() == 'true':
            cfg['testing']['vis'] = True
        else:
            cfg['testing']['vis'] = False
    if args.seed is not None:
        cfg['testing']['seed'] = args.seed
    return cfg


if __name__ == "__main__":
    args = get_args()
    cfg = load_yaml(args.config)
    cfg = load_args(cfg, args)
    print(cfg)
    seed = cfg['testing']['seed']
    model = AnoCalib(cfg, seed=seed)
    model.main()
