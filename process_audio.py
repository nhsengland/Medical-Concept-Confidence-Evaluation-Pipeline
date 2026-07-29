import pandas as pd
import librosa
import os
import soundfile as sf
import numpy as np
import yaml
import argparse
import torch
from pathlib import Path
from tqdm import tqdm
import pyloudnorm as pyln
import huggingface_hub
from inspect import signature

import dataset_prepare.custom_dataset as ds

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

class AudioProcessor:
    def __init__(self, configs):
        self.configs = configs
        self.sr = configs.get('sampling_rate', 16000)
        self.audio_cfg = configs.get('audio_processing', {})
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 1. Initialize model:function registry
        self.denoise_registry = {
            "MetricGAN+": self._denoise_metricgan,
            "SNP": self._denoise_snp
        }
        # # If you want to add more options, modify VAD registry and add functions 
        # self.vad_registry = {
        #     "Silero": self._vad_silero
        # }
        # self.vad_registry = {
        #     "filter": self._vad_silero_filter,
        #     "segment": self._segment_vad_silero
        # }
        self.norm_registry = {
            "peak": self._norm_peak,
            "rms": self._norm_rms,
            "loudness": self._norm_lufs
        }

        self.models = {}
        self._init_models()

    def _init_models(self):
        """
        Loads models based on the 'enabled' flags and methods specified in configs.
        """
        # Denoising
        denoise_cfg = self.audio_cfg.get('denoise', {})
        if denoise_cfg.get('enabled') and denoise_cfg.get('method') == "MetricGAN+":
            from speechbrain.inference.enhancement import SpectralMaskEnhancement

            print("Loading MetricGAN+...")
            self.models['enhance_gpu'] = SpectralMaskEnhancement.from_hparams(
            source="speechbrain/metricgan-plus-voicebank",
            savedir="pretrained_models/metricgan-plus-voicebank",
            run_opts={"device": self.device}
            )
            # cpu model for fallback
            self.models['enhance_cpu'] = SpectralMaskEnhancement.from_hparams(
                source="speechbrain/metricgan-plus-voicebank",
                savedir="pretrained_models/metricgan-plus-voicebank",
                run_opts={"device": "cpu"}
            )
    
        # VAD
        vad_cfg = self.audio_cfg.get('vad', {})
        if vad_cfg.get('enabled') and vad_cfg.get('method') == "Silero":
            print("Loading Silero VAD...")
            hub_dir = torch.hub.get_dir()
            repo_dir = os.path.join(hub_dir, 'snakers4_silero-vad_master')
            source = 'local' if os.path.exists(repo_dir) else 'github'
            repo = repo_dir if source == 'local' else 'snakers4/silero-vad'
            
            model, utils = torch.hub.load(repo_or_dir=repo, model='silero_vad', 
                                          source=source, trust_repo=True)
            self.models['vad'] = model
            self.models['vad_utils'] = utils


    def _denoise_metricgan(self, y):
        '''
        Enhance audio with MetricGAN+
        '''
        noisy_gpu = y.unsqueeze(0).to(self.device)
        try:
            enhanced = self.models['enhance_gpu'].enhance_batch(
                noisy_gpu, lengths=torch.tensor([1.0], device=self.device)
            )
            return enhanced.squeeze(0).cpu()

        # frequent error on GPU with long audio, fallback to CPU
        except RuntimeError as e:
            if "CUDNN_STATUS_NOT_SUPPORTED" not in str(e):
                raise
    
            tqdm.write("!! cuDNN Length Error: Processing file on CPU...")
            noisy_cpu = y.unsqueeze(0).cpu().contiguous()
            lengths_cpu = torch.tensor([1.0])
    
            with torch.no_grad():
                enhanced = self.models['enhance_cpu'].enhance_batch(
                    noisy_cpu, lengths=lengths_cpu
                )
            return enhanced.squeeze(0).cpu()

    def _denoise_snp(self, y):
        '''
        Noise reduction with spectral gating. See: https://github.com/timsainb/noisereduce for details.
        '''
        import noisereduce as nr
        y_n = y.numpy()
        y_clean = nr.reduce_noise(y=y_n, sr=self.sr)
        return torch.from_numpy(y_clean)


    def _vad_silero_filter(self, y, vad_cfg):
        """
        Silero VAD to filter non-speech frames. Returns a single tensor of concatenated speech.
        """
        get_speech_timestamps, _, _, _, collect_chunks = self.models['vad_utils']
        timestamps = get_speech_timestamps(
            y, self.models['vad'], 
            sampling_rate=self.sr, 
            threshold=vad_cfg.get('threshold', 0.5)
        )
        return collect_chunks(timestamps, y) if timestamps else None

    def vad_filter_waveform(
        self, y: torch.Tensor, vad_cfg: dict | None = None
    ) -> tuple[torch.Tensor | None, str | None]:
        """Public Silero filter API (same logic as _vad_silero_filter)."""
        if "vad_utils" not in self.models:
            raise RuntimeError(
                "Silero VAD not loaded — set audio_processing.vad.enabled=True in configs.yaml"
            )
        cfg = vad_cfg if vad_cfg is not None else self.audio_cfg.get("vad", {})
        result = self._vad_silero_filter(y, cfg)
        if result is None:
            return None, "VAD (filter): no speech detected"
        return result, None

    def _segment_vad_silero(self, y, vad_cfg):
        """
        Silero VAD segmentation. Returns a list of tensors (chunks).
        """
        get_speech_timestamps, _, _, _, collect_chunks = self.models['vad_utils']
        
        timestamps = get_speech_timestamps(
            y, self.models['vad'], 
            sampling_rate=self.sr,
            threshold=vad_cfg.get('threshold', 0.5)
        )
        
        if not timestamps:
            return []
    
        speech = collect_chunks(timestamps, y)
        
        chunk_sec = vad_cfg.get("chunk_length_sec", 20)  # read chunk_length_sec from configs, otherwise default = 20 secs.
        chunk_len = int(chunk_sec * self.sr)
        
        chunks = []
        for start in range(0, len(speech), chunk_len):
            chunk = speech[start:start + chunk_len]
            min_sec = vad_cfg.get("min_chunk_sec", 1)
            min_len = int(min_sec * self.sr)
            if len(chunk) > min_len:
                chunks.append(chunk)
        return chunks

    # Normalisation functions
    def _norm_peak(self, y):
        """
        Standard Peak Normalisation to 0dB (1.0).
        """
        return torch.from_numpy(librosa.util.normalize(y.numpy()))

    def _norm_rms(self, y):
        """
        Normalise based on RMS.
        """
        y_np = y.numpy()
        rms = np.sqrt(np.mean(y_np**2))
        target_rms = self.audio_cfg.get('normalisation', {}).get('params', {}).get('target_rms', 0.1)   # target_rms = 0.1 if not specified
        y_norm = y_np * (target_rms / (rms + 1e-9))
        peak = np.max(np.abs(y_norm))  # Clipping
        if peak > 0.99:
            y_norm = y_norm / (peak + 1e-9)
            
        return torch.from_numpy(y_norm)

    def _norm_lufs(self, y):
        """
        Normalise based on LUFS.
        """
        meter = pyln.Meter(self.sr) 
        y_np = y.numpy()
        loudness = meter.integrated_loudness(y_np)

        # target_lufs = self.audio_cfg.get('norm_target', -16.0)
        target_lufs = self.audio_cfg.get('normalisation', {}).get('params', {}).get('target_lufs', -16.0) # target_lufs = -16.0 if not specified
        y_loud = pyln.normalize.loudness(y_np, loudness, target_lufs)

        # flatten and clip
        y_loud = y_loud.flatten()
        if np.max(np.abs(y_loud)) > 0.99:
            y_loud = y_loud / (np.max(np.abs(y_loud)) + 1e-9)
        return torch.from_numpy(y_loud)

    # Pipeline
    def process_audio_file(self, input_path, output_path_base):
        """
        Processes audio files as per config flags. Returns a tuple of (list of new paths, failure_reason or None).
        """
        failure_reason = None
        try:
            if 'vad_utils' in self.models:
                y = self.models['vad_utils'][2](input_path, sampling_rate=self.sr)
            else:
                import librosa
                y_np, _ = librosa.load(input_path, sr=self.sr)
                y = torch.from_numpy(y_np)
    
            # Denoise
            d_cfg = self.audio_cfg.get('denoise', {})
            if d_cfg.get('enabled'):
                method = d_cfg.get('method')
                if method in self.denoise_registry:
                    y = self.denoise_registry[method](y)
    
            # VAD 
            v_cfg = self.audio_cfg.get('vad', {})
            processed_chunks = []
    
            if v_cfg.get('enabled'):
                mode = v_cfg.get('mode', 'filter')  # default to filter if method not specified
                chunk_sec = v_cfg.get("chunk_length_sec", 20)
                audio_len_sec = len(y) / self.sr
    
                if mode == "filter":
                    result = self._vad_silero_filter(y, v_cfg)
                    if result is None:
                        failure_reason = "VAD (filter): no speech detected, using original audio"
                        processed_chunks = [y]
                    else:
                        processed_chunks = [result]
    
                elif mode == "segment":
                    if audio_len_sec < chunk_sec:      # filter only if audio is shorter than chunk length 
                        result = self._vad_silero_filter(y, v_cfg)
                        if result is None:
                            failure_reason = "VAD (segment/filter): no speech detected, using original audio"
                            processed_chunks = [y]
                        else:
                            processed_chunks = [result]
                    else:
                        result = self._segment_vad_silero(y, v_cfg)
                        if not result:
                            failure_reason = "VAD (segment): no speech detected, using original audio"
                            processed_chunks = [y]
                        else:
                            processed_chunks = result
                else:
                    raise ValueError(f"Unknown VAD mode: {mode}")
            else:
                processed_chunks = [y]
    
            # Normalise
            final_results = []
            n_cfg = self.audio_cfg.get('normalisation', {})
    
            for i, chunk in enumerate(processed_chunks):
                if n_cfg.get('enabled'):
                    method = n_cfg.get('method', 'rms').lower()  # default to RMS if no method is specified
                    if method in self.norm_registry:
                        chunk = self.norm_registry[method](chunk)
                    else:
                        raise ValueError(
                            f"Normalization method '{method}' not recognized. "
                            f"Available methods: {list(self.norm_registry.keys())}"
                        )
        
                if len(processed_chunks) > 1:
                    p = Path(output_path_base)
                    chunk_path = str(p.with_name(f"{p.stem}_{i}{p.suffix}"))
                else:
                    chunk_path = output_path_base
    
                self._save_audio(chunk, chunk_path)
                final_results.append(chunk_path)
    
            return final_results, failure_reason

        except Exception as e:
            print(f"Error processing {input_path}: {e}")
            return [], str(e)

    def _save_audio(self, tensor, path):
        """
        Function to save based on model availability.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if 'vad_utils' in self.models:
            self.models['vad_utils'][1](path, tensor, sampling_rate=self.sr)
        else:
            import soundfile as sf
            sf.write(path, tensor.numpy(), self.sr)

def processing_loop(processor, configs, dataset_dir, csv_dir, output_dir):
    for dataset in configs["datasets"]:
        print(f"\n--- Dataset: {dataset} ---")
        csv_path = os.path.join(csv_dir, f"{dataset}.csv")
        df = pd.read_csv(csv_path)

        all_rows = []
        failed_entries = []

        for _, row in tqdm(df.iterrows(), total=len(df)):
            original_full_path = Path(row['audio']).resolve()
            relative_path = original_full_path.relative_to(Path(dataset_dir).resolve())
            new_output_path = Path(output_dir) / relative_path

            chunk_paths, failure_reason = processor.process_audio_file(
                str(original_full_path), str(new_output_path)
            )

            if not chunk_paths:
                failed_row = row.to_dict()
                failed_row['reason'] = failure_reason or "Processing error"
                failed_entries.append(failed_row)
                continue

            for path in chunk_paths:
                new_row = row.to_dict()
                new_row['audio'] = path
                new_row['original_wav'] = str(original_full_path)
                new_row['vad_warning'] = failure_reason or ""         # Log VAD failures
                all_rows.append(new_row)

        # create csv of processed audio
        if all_rows:
            processed_df = pd.DataFrame(all_rows)
            processed_df.to_csv(os.path.join(output_dir, f"{dataset}.csv"), index=False)
            print(f"--> Saved {len(processed_df)} audio files.")
        # create csv of failed audio
        if failed_entries:
            pd.DataFrame(failed_entries).to_csv(
                os.path.join(output_dir, f"{dataset}_failed.csv"), index=False
            )
        with open(os.path.join(output_dir, 'configs.yaml'), 'w') as f:
            yaml.dump(configs, f, default_flow_style=False)

def main(dataset_dir, config_path, csv_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    configs = ds.load_yaml(config_path)
    processor = AudioProcessor(configs)
    config_dir = ds.get_results_dir(configs)
    OUT = os.path.join(output_dir, 'processed_audio', config_dir)
    os.makedirs(OUT, exist_ok=True)
    print('OUTPUT_DIR:', OUT)
    
    processing_loop(processor, configs, dataset_dir, csv_dir, OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("dataset_dir", type=str, help="path where datasets are saved. If the dataset dirs don't exist, they will be saved here") 
    parser.add_argument("--config_path", type=str, default="./configs.yaml", help="where the config.yaml is saved") 
    parser.add_argument("--csv_dir", type=str, help="specify directory where dataset csv manifests are saved.") 
    parser.add_argument("--output_dir", type=str, help="output directory") 


    args = parser.parse_args()

    main(args.dataset_dir,  args.config_path, args.csv_dir, args.output_dir)