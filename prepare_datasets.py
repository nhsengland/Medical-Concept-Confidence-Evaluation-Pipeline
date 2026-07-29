import argparse
import os
from pathlib import Path
import subprocess

import dataset_prepare.custom_dataset as ds


def prepare_dataset_loop(datasets, dataset_dir, output_dir, primock_channel=None):
    print(f"Processing {datasets} datasets\n")
    for dataset in datasets:
        py_script = f"./dataset_prepare/prepare_{dataset}.py"
        if os.path.exists(py_script):
            print('*' * 100)
            print(f'Running {py_script}...\n')
            cmd = ["python", py_script, dataset_dir, "--output_dir", output_dir]
            if dataset == "primock57" and primock_channel:
                cmd.extend(["--channel", primock_channel])
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                print(f"Error: Script {py_script} failed with return code {e.returncode}")
            except Exception as e:
                print(f"An unexpected error occurred: {e}\n")
        else:
            print(f"Warning: Script {py_script} not found. Skipping {dataset}.\n")


def main(dataset_dir, config_path, output_dir, primock_channel=None):
    print(f'Reading configs from: {config_path}')
    configs = ds.load_yaml(config_path)
    datasets = configs['datasets']
    prepare_dataset_loop(datasets, dataset_dir, output_dir, primock_channel=primock_channel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("dataset_dir", type=str, help="path where datasets are saved. If the dataset dirs don't exist, they will be saved here")
    parser.add_argument("--config_path", type=str, default="./configs.yaml", help="where the config.yaml is saved")
    parser.add_argument("--output_dir", type=str, help="output directory")
    parser.add_argument(
        "--primock_channel",
        type=str,
        default=None,
        choices=["patient", "doctor", "both", "mixed"],
        help="Pass --channel to prepare_primock57.py (default: both per-channel rows)",
    )

    args = parser.parse_args()

    main(args.dataset_dir, args.config_path, args.output_dir, primock_channel=args.primock_channel)
