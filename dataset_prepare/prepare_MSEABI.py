import os
import pandas as pd
import re
import argparse
import subprocess
from pathlib import Path
import dataset_prepare.custom_dataset as ds
from tqdm import tqdm

def check_MSEABI(target_dir):
    '''
    check if the dataset dir exists, and if not download and extract
    '''
    urls = [
            "https://openslr.trmal.net/resources/83/about.html",
            "https://openslr.trmal.net/resources/83/LICENSE",
            "https://openslr.elda.org/resources/83/line_index_all.csv",
            "https://openslr.trmal.net/resources/83/dialect_info.txt",
            "https://openslr.trmal.net/resources/83/irish_english_male.zip",
            "https://openslr.trmal.net/resources/83/midlands_english_female.zip",
            "https://openslr.trmal.net/resources/83/midlands_english_male.zip",
            "https://openslr.trmal.net/resources/83/northern_english_female.zip",
            "https://openslr.trmal.net/resources/83/northern_english_male.zip",
            "https://openslr.trmal.net/resources/83/scottish_english_female.zip",
            "https://openslr.trmal.net/resources/83/scottish_english_male.zip",
            "https://openslr.trmal.net/resources/83/southern_english_female.zip",
            "https://openslr.trmal.net/resources/83/southern_english_male.zip",
            "https://openslr.trmal.net/resources/83/welsh_english_female.zip",
            "https://openslr.trmal.net/resources/83/welsh_english_male.zip"    
        ]
    if os.path.exists(target_dir):
        print(f"Directory 'MSEABI' already exists in {target_dir}. Skipping download and extraction.\n")
    else:
        print(f"'MSEABI' directory does not exist. Creating it now...\n")
        os.makedirs(target_dir)
        for url in urls:
            filename = os.path.basename(url)
            file_path = os.path.join(target_dir, filename)
            print(f"Downloading {url}...")
            subprocess.run(["wget", "-q", "-O", file_path, url], check=True)
            if filename.endswith(".zip"):
                folder_name = os.path.splitext(filename)[0]
                extract_path = os.path.join(target_dir, folder_name)
                os.makedirs(extract_path, exist_ok=True)
                print(f"Extracting {filename} to {folder_name}/...")
                subprocess.run(["unzip", "-q", "-o",  file_path, "-d", extract_path], check=True)
                print(f"Removing {filename}...")
                os.remove(file_path)
        print("Download and extraction completed.")

def create_csv(target_dir, d_configs):
    text_file = []
    data = []
    column_names = ['code', 'ID', 'label']
    meta_data = pd.read_csv(os.path.join(target_dir, 'line_index_all.csv'), header=None, names=column_names)  # read metadata
    audio_files = ds.get_file_list('wav', target_dir) # get list of audio files
    for audio in tqdm(audio_files, total=len(audio_files), desc='checking labels'): # loop through audio files and find corresponding transcript
        tag = Path(audio).stem
        group = audio.split('/')[-2]
        dialect = group.split('_')[0]
        matching_row = meta_data.loc[meta_data['ID'].str.strip() == tag.strip()]
        if not matching_row.empty:
            # normalise labels as per configs
            label = ds.pre_process_transcript(
                    matching_row['label'].values[0],   
                    d_configs,
                    )
            data.append({
                'audio': audio,
                'ID': matching_row['ID'].values[0],
                'p_tag': matching_row['code'].values[0],
                'dialect': dialect,
                'group': group,
                'label': label
            })
        else:
            text_file.append(f"{audio}|None|No label")
    df = pd.DataFrame(data)
    return df, text_file

        
    

def main(dataset_dir, config_path, output_dir):
    configs = ds.load_yaml(config_path)
    d_configs = configs['dataset']
    OUT = os.path.join(output_dir, 'datasets')
    os.makedirs(OUT, exist_ok=True)
    MSEABI_dir = os.path.join(dataset_dir,'MSEABI')
    check_MSEABI(MSEABI_dir)
    df, text_file = create_csv(MSEABI_dir, d_configs)
    Processor = ds.Audio_Processor(df, OUT, 'MSEABI',  text_file=text_file, target_SR=configs['sampling_rate'], 
                                   batch_size=configs['dataset']['batch_size'])
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("dataset_dir", type=str, help="path where datasets are saved. If the dataset dirs don't exist, they will be saved here") 
    parser.add_argument("--config_path", type=str, default="./configs.yaml", help="where the config.yaml is saved") 
    parser.add_argument("--output_dir", type=str, help="output directory") 


    args = parser.parse_args()

    main(args.dataset_dir, args.config_path, args.output_dir)