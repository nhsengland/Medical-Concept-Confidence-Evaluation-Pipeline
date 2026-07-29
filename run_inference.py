import pandas as pd
# from datasets import Dataset, Audio
from transformers import (
    pipeline,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
import sys
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
import librosa
import torch
import time
import os
import soundfile as sf
import numpy as np
import yaml
import argparse
import random
from torch.utils.data import Dataset, DataLoader
import torchaudio
from tqdm.auto import tqdm
# from nemo.collections.asr.models import EncDecCTCModel, EncDecRNNTModel

from whisper import audio as whisper_audio, DecodingOptions
SAMPLE_RATE = 16000
DEFAULT_N_MELS = 80

import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="Support for mismatched key_padding_mask.*")


import dataset_prepare.custom_dataset as ds

os.environ["HF_DATASETS_AUDIO_BACKEND"] = "soundfile"

def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"set seed: {str(seed)}")

# Dataset class for OLMo
class AudioDataset(Dataset):
    def __init__(self, df, sr=16000):
        self.paths = df["audio"].tolist()
        self.sr = sr

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        audio, sr = torchaudio.load(path)

        if sr != self.sr:
            audio = torchaudio.functional.resample(audio, sr, self.sr)

        if audio.shape[0] > 1:
            audio = audio.mean(dim=0)

        return path, audio.squeeze(0)

def collate_fn(batch):
    paths, audios = zip(*batch)
    return list(paths), list(audios)

# olmo dataset class for short form audio
class OlmoShortFormDataset(Dataset):
    def __init__(self, df, n_mels=DEFAULT_N_MELS):
        self.paths = df["audio"].tolist()
        self.n_mels = n_mels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        audio_arr = whisper_audio.load_audio(path, sr=SAMPLE_RATE)
        audio_arr = whisper_audio.pad_or_trim(audio_arr).astype(np.float32)
        mel = whisper_audio.log_mel_spectrogram(audio_arr, n_mels=self.n_mels)
        return path, audio_arr, mel

def collate_short_form(batch):
    paths, audio_arrs, mels = zip(*batch)
    return list(paths), list(audio_arrs), torch.stack(mels)

# Dataset class for whisper generate
class WhisperDataset(Dataset):
    def __init__(self, df):
        self.paths = df["audio"].tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        audio, _ = librosa.load(path, sr=16000)
        return path, audio
        
def make_collate_fn(processor):
    def collate_fn(batch):
        paths, audios = zip(*batch)
        inputs = processor(
            list(audios),
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        return list(paths), inputs.input_features

    return collate_fn

def is_whisper(model_id):
    return "whisper" in model_id.lower()

def is_parakeet(model_id):
    return "parakeet" in model_id.lower()

def is_olmo(model_id):
    return "olmo" in model_id.lower()


# NEMO ASR models still under development.
def run_inference_parakeet_ctc(df, nemo_model, device):
    nemo_model.eval()
    nemo_model.to(device)

    results = []

    for path in tqdm(
        df["audio"].tolist(),
        desc="Parakeet CTC inference",
        # position=2,
        # leave=False,
    ):
        audio, sr = sf.read(path)
        # assert sr == 16000, "Parakeet expects 16kHz audio"
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        # Handle stereo
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        audio = torch.tensor(audio, dtype=torch.float32, device=device)

        with torch.no_grad():
            # logits = nemo_model(audio.unsqueeze(0))
            # text = nemo_model.decoding.ctc_decoder_predictions_tensor(
            #     logits
            # )[0]
            text = nemo_model.transcribe([path])[0]
        results.append(text)

    return results



def run_inference_olmo(df, model, batch_size=4, num_workers=4, short_form=False, device=None):

    if short_form:
        dataset = OlmoShortFormDataset(df)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_short_form,
        )
        results = []
        with torch.no_grad():
            for paths, _, mel_batch in tqdm(
                dataloader,
                desc="OLMo short-form inference",
                total=len(dataloader),
                file=sys.stderr,
            ):
                mel_batch = mel_batch.to(device)
                options = DecodingOptions(language="en", without_timestamps=True)
                decoded = model.decode(mel_batch, options)
                results.extend(r.text for r in decoded)
        return results

    else:
        dataset = AudioDataset(df)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )
        results = []
        with torch.no_grad():
            for paths, audio_batch in tqdm(
                dataloader,
                desc="OLMo long-form inference",
                total=len(dataloader),
                file=sys.stderr,
            ):
                for audio in audio_batch:
                    audio = audio.numpy()
                    out = model.transcribe(audio)
                    results.append(out["text"])
        return results




def run_inference_whisper_generate(df, model, processor, device, batch_size=4):

    model.eval()
    model.to(device)

    model_dtype = next(model.parameters()).dtype

    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="english",
        task="transcribe",
    )

    dataset = WhisperDataset(df)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=make_collate_fn(processor),
        pin_memory=True,
    )

    results = []

    with torch.no_grad():
        for paths, input_features in tqdm(
            dataloader,
            desc="Whisper generate inference",
            total=len(dataloader),
            file=sys.stderr,
            disable=False,   
            dynamic_ncols=True,
        ):

            input_features = input_features.to(device).to(model_dtype)

            predicted_ids = model.generate(
                input_features=input_features,
                forced_decoder_ids=forced_decoder_ids,
                return_timestamps=True,
                language="english",
                task="transcribe",
            )

            texts = processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True,
            )

            results.extend(texts)

    return results

def whisper_uses_generate(dataset_name, shortform_datasets):
    return dataset_name in shortform_datasets

def run_inference(
    df,
    pipe,
    batch_size,
    chunk_length,
    model_id,
    dataset,
    shortform_datasets,
    model=None,
    processor=None,
    device=None,
):
    is_whisper = "whisper" in model_id.lower()

    if is_whisper and whisper_uses_generate(dataset, shortform_datasets):
        return run_inference_whisper_generate(
            df=df,
            model=model,
            processor=processor,
            device=device,
            batch_size=batch_size
        )
    if is_whisper:
        assert pipe is not None, "Whisper pipeline was not initialized"
    
    if is_parakeet(model_id):
        return run_inference_parakeet_ctc(
            df, model, device
        )

    if is_olmo(model_id):
        return run_inference_olmo(
            df=df,
            model=model,
            batch_size=batch_size,
            short_form=dataset in shortform_datasets,
            device=device,
        )
    
    # ---- Pipeline path ----
    def data_generator():
        for path in df["audio"]:
            yield path

    pipe_kwargs = {
        "batch_size": batch_size,
        "chunk_length_s": chunk_length,
    }

    results = []

    pipe_iter = pipe(data_generator(), **pipe_kwargs)

    for out in tqdm(
        pipe_iter,
        total=len(df),
        desc=f"{model_id.split('/')[-1]} inference",
        file=sys.stderr,
        disable=False,
        dynamic_ncols=True,
        # position=2,
        # leave=False,
    ):
        results.append(out["text"])

    return results

def inference_loop(configs, csv_dir, output_dir, device):

    for model_id in configs["ASR"]["ASR_models"]:
        print(f"\n=== Model: {model_id} ===")

        is_whisper = "whisper" in model_id.lower()

        if is_whisper:
            processor = WhisperProcessor.from_pretrained(model_id)
            model = WhisperForConditionalGeneration.from_pretrained(
                model_id,
                dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            ).to(device)

            pipe = pipeline(
                    "automatic-speech-recognition",
                    model=model_id,
                    device=0 if torch.cuda.is_available() else -1,
                    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    chunk_length_s=configs["ASR"]["chunk_length_s"],
                    stride_length_s = configs["ASR"]["stride_length_s"],
                    # stride_length_s=min(5, configs["ASR"]["chunk_length_s"] // 3),
                    generate_kwargs={
                        "language": "english",
                        "task": "transcribe",
                    },
                )
        elif is_parakeet(model_id):
            if "ctc" in model_id:
                model = EncDecCTCModel.from_pretrained(model_name="parakeet-ctc")
            else:
                model = EncDecRNNTModel.from_pretrained(model_name="parakeet-rnnt")
            model = model.to(device)
            pipe = None
            processor = None
        elif is_olmo(model_id):
            import olmoasr
            size = model_id.replace("olmo-", "")
            model = olmoasr.load_model(size, inference=True)
            pipe = None
            processor = None
        # elif is_olmo(model_id):
        #     processor = AutoProcessor.from_pretrained(model_id)
        
        #     model = AutoModelForSpeechSeq2Seq.from_pretrained(
        #         model_id,
        #         torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        #     ).to(device)
        #     pipe = None
        else:
            pipe = pipeline(
                "automatic-speech-recognition",
                model=model_id,
                device=0 if torch.cuda.is_available() else -1,
                dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            model = None
            processor = None

        for dataset in configs["datasets"]:
            csv_path = os.path.join(csv_dir, f"{dataset}.csv")
            print(f"\n--- Dataset: {dataset} from {csv_path} ---")
            df = pd.read_csv(csv_path).copy()
            # merge transcripts if audio was segmented
            df = merge_segment_df(df)
            total_audio_s = df["duration"].sum()

            start = time.time()

            df["prediction"] = run_inference(
                df=df,
                pipe=pipe,
                batch_size=configs["ASR"]["batch_size"],
                chunk_length=configs["ASR"]["chunk_length_s"],
                model_id=model_id,
                dataset=dataset,
                shortform_datasets = configs["ASR"]['shortform_datasets'],
                model=model,
                processor=processor,
                device=device,
            )

            elapsed = time.time() - start
            rtf = elapsed / total_audio_s

            df["rtf"] = rtf
            df["elapsed_s"] = elapsed
            
            if is_whisper and dataset in configs["ASR"]['shortform_datasets']:
                method = 'generate'
            elif is_olmo(model_id):
                if dataset in configs["ASR"]['shortform_datasets']:
                    method = 'decode'
                else:
                    method = 'transcribe'
            else:
                method = 'chunk'
            out_path = os.path.join(
                output_dir, f"{dataset}_{model_id.split('/')[-1]}{method}.csv"
            )
            df.to_csv(out_path, index=False)

        del pipe, model
        torch.cuda.empty_cache()





def merge_segment_df(df):
    '''
    Convert VAD segmented df to be consistent with non-segmented manifests. Merge segmented audio by original wav and 
    concatenate segmented transcript predictions.
    '''
    if 'original_wav' not in df.columns:
        return df
    merged_rows = []
    for original_wav, group in df.groupby('original_wav', sort=False):
        merged_row = group.iloc[0].to_dict()
        merged_row['audio'] = original_wav
        merged_row['original_wav'] = original_wav

        if 'prediction' in group.columns:
            merged_row['prediction'] = ' '.join(
                group['prediction'].dropna().astype(str).tolist()
            )
        merged_rows.append(merged_row) 
    return pd.DataFrame(merged_rows).reset_index(drop=True)
    

def main(dataset_dir, config_path, input_dir, output_dir):
    # read .yaml config, set seed
    print(f'Reading configs from: {config_path}')
    configs = ds.load_yaml(config_path)
    seed = configs['seed']
    set_global_seed(seed)

    # create output dir, and name results dir depending on audio processing steps selected
    config_dir = ds.get_results_dir(configs)

    if input_dir is not None:
        INPUT_DIR = input_dir
    else:
        INPUT_DIR = os.path.join(output_dir, "processed_audio", config_dir)

    print('INPUT DIR: ', INPUT_DIR)

    if not os.path.exists(INPUT_DIR):
        raise ValueError(f"Input directory does not exist: {INPUT_DIR}")
    
    # create output dir
    OUT = os.path.join(output_dir, 'ASR_results', config_dir)
    print('OUTPUT DIR = ', OUT)
    os.makedirs(OUT, exist_ok=True)
    
    # save copy of .yaml for reference
    with open(os.path.join(OUT, 'configs.yaml'), 'w') as f:
        yaml.dump(configs, f, default_flow_style=False)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # call inference loop with csv_dir where df manifests are saved, and results dir args.
    inference_loop(configs, INPUT_DIR, OUT, device)




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("dataset_dir", type=str, help="path where datasets are saved. If the dataset dirs don't exist, they will be saved here") 
    parser.add_argument("--config_path", type=str, default="./configs.yaml", help="where the config.yaml is saved") 
    parser.add_argument("--input_dir", type=str, default=None, help="specify where the input csv manifests are, will be auto-generated from configs if not specified") 
    parser.add_argument("--output_dir", type=str, help="output directory", required=True) 


    args = parser.parse_args()

    main(args.dataset_dir,  args.config_path, args.input_dir, args.output_dir)