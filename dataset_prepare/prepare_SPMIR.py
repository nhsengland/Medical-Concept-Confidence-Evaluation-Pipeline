import os
import pandas as pd
import requests
import zipfile
from io import BytesIO
import re
import argparse
from pathlib import Path
import string
from tqdm import tqdm
tqdm.pandas()
import logging
logging.getLogger("nemo_text_processing.inverse_text_normalization").setLevel(logging.ERROR)

import dataset_prepare.custom_dataset as ds

def clean_transcript_SPMIR(file_path, d_configs):
    '''
    Clean transcripts and normalise
    '''
    if not os.path.exists(file_path):
        return ""
    try:
        with open(file_path, 'r', encoding='utf-8') as f: # standard UTF-8 
            content = f.read()
    except UnicodeDecodeError: # UTF-16 if UTF-8 fails
        with open(file_path, 'r', encoding='utf-16') as f:
            content = f.read()
    except Exception as e:
        print(f"Could not read file {file_path}: {e}")
        return ""
    # process transcript files:  regex lfor"Word:" at the start of line, ^[A-Za-z]+:\s* matches 'Doctor: ' or 'Patient: ' in transcript files
    text = re.sub(r'^[A-Za-z]+:\s*', '', content, flags=re.MULTILINE)
    text = text.replace('\n', ' ')
    # normalise labels as per configs
    text = ds.pre_process_transcript(text, d_configs)
    return text

def check_SPMIR(dataset_dir, SPMIR_dir):
    '''
    check if dataset exists, and if not download and extract
    '''
    url = "https://springernature.figshare.com/ndownloader/files/30598530" # url download from Springer website 
    if os.path.exists(SPMIR_dir):
        print(f"Directory 'SPMIR' already exists in {SPMIR_dir}. Skipping download and extraction.\n")
    else:
        print(f"'SPMIR' directory does not exist. Creating it now...\n")
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status() # Check for HTTP errors
            
            print("Download complete. Extracting files...\n")
            
            # extract using BytesIO
            with zipfile.ZipFile(BytesIO(response.content)) as zip_ref:
                zip_ref.extractall(dataset_dir)
            
            extracted_data_path = os.path.join(dataset_dir, 'Data')

            if os.path.exists(extracted_data_path):
                os.rename(extracted_data_path, SPMIR_dir)
                print(f"Renamed 'data' to 'SPMIR' successfully. Dataset saved to: {SPMIR_dir}\n")
            else:
                print("Warning: Expected a folder named 'data' but didn't find it.\n")
            
            
        except Exception as e:
            print(f"An error occurred during download/extraction: {e}\n")

def make_csv_SPMIR(SPMIR_dir):
    data = []
    audio_files = ds.get_file_list(['.wav', '.mp3'], SPMIR_dir) # get list of audio files
    text_files = ds.get_file_list('.txt', SPMIR_dir) # get transcript files
    transcript_dir = os.path.join(SPMIR_dir, "Clean Transcripts")
    for audio_path in sorted(audio_files): # loop through audio files, find corresponding transcript files
        tag = Path(audio_path).stem
        prefix = tag[:3]
        transcript_file = os.path.join(transcript_dir, f"{tag}.txt")
        if os.path.exists(transcript_file):
            data.append({
                "audio": audio_path,
                "transcript_file": transcript_file,
                "code": prefix
            })
        else:
            print(f'Incomplete transcripts for: {audio_path}')
    return pd.DataFrame(data)


def main(dataset_dir, config_path, output_dir):
    configs = ds.load_yaml(config_path)
    d_configs = configs['dataset']
    OUT = os.path.join(output_dir, 'datasets')
    os.makedirs(OUT, exist_ok=True)
    SPMIR_dir = os.path.join(dataset_dir,'SPMIR')
    check_SPMIR(dataset_dir, SPMIR_dir)
    df = make_csv_SPMIR(SPMIR_dir)
    print('Pre-processing transcripts...')
    df['label'] = df['transcript_file'].progress_apply(clean_transcript_SPMIR, d_configs=d_configs)
    Processor = ds.Audio_Processor(df, OUT, 'SPMIR', target_SR=configs['sampling_rate'], batch_size=d_configs['batch_size'])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("dataset_dir", type=str, help="path where datasets are saved. If the dataset dirs don't exist, they will be saved here") 
    parser.add_argument("--config_path", type=str, default="./configs.yaml", help="where the config.yaml is saved") 
    parser.add_argument("--output_dir", type=str, help="output directory") 


    args = parser.parse_args()

    main(args.dataset_dir, args.config_path, args.output_dir)