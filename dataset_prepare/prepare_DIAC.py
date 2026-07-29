import os
import pandas as pd
import re
import argparse
import requests
import subprocess
import tarfile
import glob
from pathlib import Path
import shutil

import dataset_prepare.custom_dataset as ds


def check_DIAC(DIAC_dir):
    data_dir = os.path.join(DIAC_dir, "data")
    # Download dataset
    if os.path.isdir(DIAC_dir) and os.path.exists(data_dir):
        print(f"Directory 'DIAC' already exists. Skipping download.")
    else:
        print(f"'DIAC' directory does not exist. Creating it now...")
        os.makedirs(DIAC_dir, exist_ok=True)
        command = [
            "wget", "-r", "-np", "-nH", "--cut-dirs=1",
            "-P", DIAC_dir, "-R", "index.html*",
            "REDACTED"     # Downlaod link redacted, please request dataset access and update this link once you have access.
        ]
        try:
            print("Starting download...")
            subprocess.run(command, check=True)
            print("Download complete!")
        except subprocess.CalledProcessError as e:
            print(f"Download failed: {e}")
            return

    # Extract .tar files, and clean up
    tar_files = glob.glob(os.path.join(data_dir, "*.tar.gz"))
    for tar_path in tar_files:
        folder_name = tar_path.replace(".tar.gz", "")
        if os.path.isdir(folder_name):
            print(f"Folder {os.path.basename(folder_name)} already exists. Removing redundant .tar.gz...")
            os.remove(tar_path)
            continue
        try:
            print(f"Extracting {os.path.basename(tar_path)}...")
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=data_dir)
            print(f"Extraction successful. Deleting {os.path.basename(tar_path)} to save space.")
            os.remove(tar_path)
        except Exception as e:
            print(f"Failed to process {tar_path}: {e}")
            print("Keeping .tar.gz file for manual inspection.")
            
        # The dataset includes multiple features, the following code will delete these to save space, delete/comment below if you wish to keep this
        features_path = os.path.join(folder_name, "features")
        if os.path.isdir(features_path):
            try:
                print(f"Removing features directory at {features_path}...")
                shutil.rmtree(features_path)
            except Exception as e:
                print(f"Could not remove features dir: {e}")
    print("Cleanup and extraction complete.")



def create_csv(target_dir, configs):
    '''
    create a .csv manifest
    '''
    d_configs = configs['dataset']
    data = []
    # read metadata
    meta_df = pd.read_csv(os.path.join(target_dir, 'labels', 'detailed_lables.csv'))
    meta_df.iloc[:, 0] = meta_df.iloc[:, 0].astype(str).str.strip()
    meta_lookup = meta_df.set_index(meta_df.columns[0]).to_dict('index')
    data_dir = os.path.join(target_dir, 'data')
    # get audio and text files
    audio_files = ds.get_file_list('.wav', data_dir)
    text_files = ds.get_file_list('.csv', target_dir)
    # loop through audio files and transcripts
    for audio_path in audio_files:
        audio_p = Path(audio_path)
        transcript_name = audio_p.name.replace('_AUDIO', '_Transcript').replace('.wav', '.csv')
        transcript_p = audio_p.parent / transcript_name
        if transcript_p.exists():
            participant = audio_path.split('/')[-2]
            part_id = str(participant.split('_')[0]).strip()
            label_df = pd.read_csv(transcript_p)
            transcript_text = ". ".join(label_df['Text'].dropna().astype(str).str.strip())
            # normalise labels as per configs
            label = ds.pre_process_transcript(transcript_text, d_configs)
            row_data = {
                'audio': audio_path,
                        'label': label,
                        'participant_id': part_id,       
                }
            if part_id in meta_lookup:
                row_data.update(meta_lookup[part_id])
            else:
                print(f"Warning: No metadata found for ID {part_id}")
            data.append(row_data)
        else:
            print(f'Incomplete transcripts for: {audio_path}, {transcript_p}')
    
    df = pd.DataFrame(data)
    if 'Depression_label' in df.columns and 'PTSD_label' in df.columns:
        # Create condition labels, i.e. Control, Dep_Only, PTSD_Only and Combined.
        df['combined_condition'] = (
            'D' + df['Depression_label'].astype(str) + 
            '_P' + df['PTSD_label'].astype(str)
        )
        mapping = {"D0_P0": "Control", "D1_P0": "Dep_Only", "D0_P1": "PTSD_Only", "D1_P1": "Combined"}
        df['combined_condition'] = df['combined_condition'].map(mapping)
    return df
    
                        

def main(dataset_dir, config_path, output_dir):
    configs = ds.load_yaml(config_path)
    d_configs = configs['dataset']
    OUT = os.path.join(output_dir, 'datasets')
    os.makedirs(OUT, exist_ok=True)
    DIAC_dir = os.path.join(dataset_dir, 'DIAC')
    check_DIAC(DIAC_dir)
    df = create_csv(DIAC_dir, configs)
    Processor = ds.Audio_Processor(df, OUT, 'DIAC', target_SR=configs['sampling_rate'], batch_size=d_configs['batch_size'])
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("dataset_dir", type=str, help="path where datasets are saved. If the dataset dirs don't exist, they will be saved here") 
    parser.add_argument("--config_path", type=str, default="./configs.yaml", help="where the config.yaml is saved") 
    parser.add_argument("--output_dir", type=str, help="output directory") 


    args = parser.parse_args()

    main(args.dataset_dir, args.config_path, args.output_dir)