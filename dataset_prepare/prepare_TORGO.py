import os
import tarfile
import glob
import pandas as pd
import json
import subprocess
from tqdm import tqdm
tqdm.pandas()
import librosa
import numpy as np
import random
import yaml
import argparse
import re
from whisper_normalizer.basic import BasicTextNormalizer
import dataset_prepare.custom_dataset as ds

import logging
logging.getLogger("nemo_text_processing.inverse_text_normalization").setLevel(logging.ERROR)



class TORGO_Processor():
    def __init__(self, dataset_dir, output_dir, configs):
        self.d_configs = configs['dataset']
        self.OUT = os.path.join(output_dir, 'datasets')
        os.makedirs(self.OUT, exist_ok=True)
        TORGO_dir = os.path.join(dataset_dir,'TORGO')
        self.TORGO_dir = TORGO_dir
        self.text_file = []
        self.check_TORGO(self.TORGO_dir)
        self.wav_lst, self.txt_lst = self.wav_txt_lst(self.TORGO_dir)
        print('loading transcripts...')
        self.text_labels = self.get_labels(self.txt_lst)
        self.df = self.make_csv(self.OUT, self.wav_lst, self.text_labels, self.text_file, self.d_configs)
    
    def wav_txt_lst(self, dataset_dir):
        '''
        traverse dirs and make a list of all .wav files, and a list of all .txt files
        '''
        wav_lst = glob.glob(os.path.join(dataset_dir, "**/*.wav"), recursive=True)
        text_lst = glob.glob(os.path.join(dataset_dir, "**/*.txt"), recursive=True)
        print("total .wav audio files {}".format(len(wav_lst)))
        print("total .txt transcript files {}".format(len(text_lst)))
        return wav_lst, text_lst

    def check_TORGO(self, TORGO_dir):
        '''
        check if the TORGO directory exists, if False download and extract files from the TORGO database website (https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html).
        '''
        # Define the URLs for the files to download. These are the links from the TORGO database website.
        urls = [
            "https://www.cs.toronto.edu/~complingweb/data/TORGO/F.tar.bz2",
            "https://www.cs.toronto.edu/~complingweb/data/TORGO/FC.tar.bz2",
            "https://www.cs.toronto.edu/~complingweb/data/TORGO/M.tar.bz2",
            "https://www.cs.toronto.edu/~complingweb/data/TORGO/MC.tar.bz2"
        ]
        # check TORGO dir
        if os.path.isdir(TORGO_dir):
            print(f"Directory 'TORGO' already exists in {TORGO_dir}. Skipping download and extraction.")
        else:
            print(f"'TORGO' directory does not exist. Creating it now...")
            os.makedirs(TORGO_dir)

            # Download and extract files
            for url in urls:
                filename = os.path.basename(url)
                file_path = os.path.join(TORGO_dir, filename)

                print(f"Downloading {url}...")
                subprocess.run(["wget", "-q", "-O", file_path, url], check=True)

                print(f"Extracting {filename}...")
                if tarfile.is_tarfile(file_path):
                    with tarfile.open(file_path, 'r:bz2') as tar:
                        tar.extractall(path=TORGO_dir)
                else:
                    print(f"Error: {filename} is not a valid tar.bz2 file.")

                # Clean up the downloaded tar.bz2 file
                print(f"Removing {filename}...")
                os.remove(file_path)

            print("Download and extraction completed.")
    
    def get_labels(self, text_files):
        '''
        create a dictionary of tag: label for processing
        '''
        text_labels = {}
        punc = '!"#$%&()*+,-./:;<=>?@[\]^_`{|}~'    #punctuation to filter, edit as required
        for txtf in tqdm(sorted(text_files),total=len(text_files)):
            ttag = txtf.split('.')
            temp = " ".join(ttag[0:-1])
            ttemp = temp.split('/')
            tag = "".join(ttemp[0:-2])  # rootdirSpkSessionN
            tag2 = tag + ttemp[-1] # rootdirSpkSessionNWAV_ID
            with open(txtf, "r") as f:
                full_text = f.read().replace('\n', ' ').strip()
            if not full_text:
                continue
            text_labels[tag2] = full_text
        return text_labels
    

    def process_transcripts(self, df):
        '''
        pre-process transcripts
        '''
        # list of filter words, edit as required
        filter_words = ['JPG', 'JPEG', 'AHPEEE', 'PAHTAHKAH', 'PAH-TAH-KAH', 'PAH TAH', 'EEEPAH', 'FOR 5 SECONDS', 
                    'HE WILL ALLOW A RARE', "SAY 'OA' AS IN COAT", 'EEE', 'SAY OA', 
                    'RELAX YOUR MOUTH', 'XXX']
        pattern = '|'.join(filter_words)
        mask = df['label'].str.contains(pattern, case=False, na=False)
        removed_rows = df[mask]
        for _, row in removed_rows.iterrows():
            self.text_file.append(f"{row['audio']}|{row['label']}|filter word")
        return df[~mask].copy()
    
    def make_csv(self, output_dir, wav_lst, text_labels, text_file, d_configs):
        '''
        create a csv manifest
        '''
        # dictionary of torgo dysarthric speaker: FDA sentence intelligibilty rating
        sev_dict = {'a': ['TORGO_F03', 'TORGO_F04', 'TORGO_M03'],
            'c': ['TORGO_M05'],
            'c/d': ['TORGO_M02'],
            'd/e': ['TORGO_F01', 'TORGO_M01', 'TORGO_M04']}
        speaker_to_sev = {speaker: sev for sev, speakers in sev_dict.items() for speaker in speakers}
        # substitution dictionary to correct direct instructions, edit as required
        subs_dict = {
                        "read as in i can read": "read", 
                        "lead as in i will lead you": "lead", 
                        "tear as in tear up that paper": "tear", 
                        "tear as in tear in my eye": "tear", 
                        "bow as in bow and arrow": "bow"
                    }

        TORGO = ['F01', 'F03', 'F04', 'M01', 'M02', 'M03', 'M04', 'M05']  #specify dysarthric speakers here
        TORGO_control = ['FC01', 'FC02', 'FC03', 'MC01', 'MC02', 'MC03', 'MC04'] # control speakers
        csv_data = [['audio', 'speaker', 'corpus', 'label', 'ID', 'mic']] #headers
        # loop through audio files, create ID and find corresponding transcript via ID
        for audio in sorted(wav_lst):
            ttag = audio.split('.')
            temp = " ".join(ttag[0:-1])
            ttemp = temp.split('/')
            tag = "".join(ttemp[0:-2]) #rootdirSpkSessionN
            tag2 = tag + ttemp[-1]
            spk = ttemp[-4]
            speaker = f"TORGO_{spk}"
            mic = ttemp[-2].split('_')[-1]
            if spk in TORGO:
                corpus = 'TORGO'
            else:
                corpus = 'TORGO_control'
            if tag2 in text_labels:
                if subs_dict and text_labels[tag2] in subs_dict:
                    lab = text_labels[tag2] 
                    label = subs_dict[lab]
                else:
                    label = text_labels[tag2]
                csv_data.append([audio, speaker, corpus, label, tag2, mic])
            else:
                self.text_file.append(f"{audio}|None|No label")
        df = pd.DataFrame(csv_data[1:], columns=csv_data[0])  # Skip the header row
        df['intelligibility'] = df['speaker'].map(speaker_to_sev).fillna('control_speaker')
        filtered_df = self.process_transcripts(df)
        # pre-process transcripts as per configs
        filtered_df['label'] = filtered_df['label'].progress_apply(
            ds.pre_process_transcript, 
            d_configs=d_configs
        )
        return filtered_df


def main(dataset_dir, config_path, output_dir):
    configs = ds.load_yaml(config_path)
    Process_TORGO = TORGO_Processor(dataset_dir, output_dir, configs)
    df = Process_TORGO.df 
    OUT = Process_TORGO.OUT
    text_file = Process_TORGO.text_file
    Processor = ds.Audio_Processor(df, OUT, 'TORGO', DURATION_MAX=60, text_file=text_file, target_SR=configs['sampling_rate'],
                                   batch_size=configs['dataset']['batch_size'])
    checked_csv = Processor.checked_csv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("dataset_dir", type=str, help="path where datasets are saved. If the dataset dirs don't exist, they will be saved here")
    parser.add_argument("--config_path", type=str, default="./configs.yaml", help="where the config.yaml is saved") 
    parser.add_argument("--output_dir", type=str, help="output directory") 


    args = parser.parse_args()

    main(args.dataset_dir, args.config_path, args.output_dir)