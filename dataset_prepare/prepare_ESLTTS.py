import os
import tarfile
import glob
import pandas as pd
import json
import subprocess
from tqdm import tqdm
import librosa
import numpy as np
import random
import yaml
import argparse
import re
import gdown
import zipfile
from pathlib import Path

import dataset_prepare.custom_dataset as ds

def check_ESLTTS(target_dir):
    '''
    check if the ESLTTS dit exists, and if not downoad and extract the dataset
    '''
    if os.path.exists(target_dir) and os.listdir(target_dir):
        print(f"Directory 'ESLTTS' already exists in {target_dir}. Skipping download and extraction.\n")
    else:
        print(f"'ESLTTS' directory does not exist. Creating it now...\n")
        # download dataset using gdown
        file_id = "1ChQ_z-TxvKWNUbUMWnbyjM2VY3v2SKEi"
        url = f'https://drive.google.com/uc?id={file_id}'
        
        parent_dir = os.path.dirname(target_dir)
        zip_path = os.path.join(parent_dir, "ESLTTS_temp.zip")
        os.makedirs(parent_dir, exist_ok=True)
        
        try:
            gdown.download(url, zip_path, quiet=False)
            
            print(f"Extracting files into {target_dir}...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(target_dir)

            os.remove(zip_path)    # remove .zip
            print("Download and extraction completed.")
            
        except Exception as e:
            print(f"An error occurred: {e}")

def make_csv(target_dir, configs):
    d_configs = configs['dataset']
    data = []
    # get audio and text files
    audio_files = ds.get_file_list(['.wav', '.mp3', '.flac'], target_dir)  
    text_files = ds.get_file_list('.txt', target_dir)
    for audio_path in audio_files:
        audio_p = Path(audio_path)
        tag = audio_p.stem
        transcript_p = audio_p.with_suffix('.txt')
        if transcript_p.exists():
            with open(transcript_p, 'r', encoding='utf-8') as f:
                transcript_text = f.read().strip()
            # normalise labels as per configs
            label = ds.pre_process_transcript(
                                transcript_text,   
                                d_configs,
                                )
            esl_dir = audio_path.split('/')[-2]
            esl = '_'.join(esl_dir.split('_')[0:1])
            data.append({
                    'audio': audio_path,
                    'label': label,
                    'esl_dir': esl_dir,
                    'esl': esl
                    })
        else:
            print(f'Incomplete transcripts for: {audio_path}')
        
    df = pd.DataFrame(data)
    return df
    

def main(dataset_dir, config_path, output_dir):
    configs = ds.load_yaml(config_path)
    d_configs = configs['dataset']
    OUT = os.path.join(output_dir, 'datasets')
    os.makedirs(OUT, exist_ok=True)
    ESLTTS_dir = os.path.join(dataset_dir,'ESLTTS')
    check_ESLTTS(ESLTTS_dir)
    df = make_csv(ESLTTS_dir, configs)
    Processor = ds.Audio_Processor(df, OUT, 'ESLTTS', target_SR=configs['sampling_rate'], batch_size=d_configs['batch_size'])



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("dataset_dir", type=str, help="path where datasets are saved. If the dataset dirs don't exist, they will be saved here") 
    parser.add_argument("--config_path", type=str, default="./configs.yaml", help="where the config.yaml is saved") 
    parser.add_argument("--output_dir", type=str, help="output directory") 


    args = parser.parse_args()

    main(args.dataset_dir, args.config_path, args.output_dir)