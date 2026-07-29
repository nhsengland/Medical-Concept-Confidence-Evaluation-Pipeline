import argparse
import yaml 
import os 
import re
import string
import json
import ast
import subprocess
import pandas as pd
from contextlib import contextmanager
from pathlib import Path
from tqdm import tqdm
tqdm.pandas()
import logging
logging.getLogger("nemo_text_processing.inverse_text_normalization").setLevel(logging.ERROR)

import dataset_prepare.custom_dataset as ds


@contextmanager
def working_directory(path):
    """Changes working directory and returns to previous on exit (below code moves between repo and dataset dir)."""
    prev_cwd = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev_cwd)

def check_primock57(primock_dir, output_dir):
    '''
    check if dataset dir exists, if not download using git-lfs
    '''
    github_path = "https://github.com/babylonhealth/primock57.git"
    if not os.path.exists(primock_dir):
        print(f"PriMock57 dataset not found. Cloning into {primock_dir}...")
        try:
            subprocess.run(["git", "clone", github_path, str(primock_dir)], check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error cloning repository: {e}")
    else:
        print(f"Primock57 dataset already exists at {primock_dir}. Skipping clone.")


def primock_transcript_segments(file_path):
    """Return Doctor/Patient turn lines before flattening (for segment-aware NER)."""
    if not os.path.exists(file_path):
        return []
    with open(file_path, "r") as f:
        content = f.read()
    segments = []
    for line in content.splitlines():
        line = re.sub(r"^[A-Za-z]+:\s*", "", line).strip()
        if line:
            segments.append(line)
    return segments


def clean_transcript_primock(file_path, d_configs):
    segments = primock_transcript_segments(file_path)
    if not segments:
        return ""
    # Normalise each turn separately, then join for the flat label used by WER.
    return " ".join(ds.pre_process_transcript(seg, d_configs) for seg in segments)



def format_to_tag(filename):
    '''
    Inconsistent IDs between audio files and metadata, use this function to normalise
    '''
    name = Path(filename).stem
    numbers = re.findall(r'\d+', name)
    if len(numbers) >= 2:
        day_num = numbers[0]
        cons_num = numbers[1].zfill(2) # Turns "1" into "01"
        return f"day{day_num}_consultation{cons_num}"
    return name

def get_clinician_sessions(primock_dir):
    c1_raw = ds.get_file_list('.xlsx', os.path.join(primock_dir, "consultation_checklists", 'Clinician_1'))
    c2_raw = ds.get_file_list('.xlsx', os.path.join(primock_dir, "consultation_checklists", 'Clinician_2'))
    # normalise raw paths into clean tags, e.g. 'day1_consultation01'
    clinician_1_checklist = [format_to_tag(x) for x in c1_raw]
    clinician_2_checklist = [format_to_tag(x) for x in c2_raw]
    return clinician_1_checklist, clinician_2_checklist

def clean_transcript_from_textgrid(tg_path, d_configs):
    """Channel-specific reference label from a single TextGrid."""
    from MC_extraction import reference_segments_from_textgrid

    segments = reference_segments_from_textgrid(Path(tg_path))
    if not segments:
        return ""
    return " ".join(ds.pre_process_transcript(seg, d_configs) for seg in segments)


def segments_from_textgrid(tg_path):
    from MC_extraction import reference_segments_from_textgrid

    return reference_segments_from_textgrid(Path(tg_path))


def build_channel_manifest(primock_dir, esl_dict, channel: str):
    """Per-channel WAV + TextGrid rows (no SoX mixed audio)."""
    audio_dir = os.path.join(primock_dir, "audio")
    tg_dir = os.path.join(primock_dir, "transcripts")
    tags = sorted(
        {
            p.replace("_patient.TextGrid", "").replace("_doctor.TextGrid", "")
            for p in os.listdir(tg_dir)
            if p.endswith(".TextGrid")
        }
    )
    clinician_1_checklist, clinician_2_checklist = get_clinician_sessions(primock_dir)
    ch_list = ["patient", "doctor"] if channel == "both" else [channel]
    data = []
    for tag in tags:
        if tag not in esl_dict:
            print(f"Warning: {tag} missing from primock_esl.yaml — skipping")
            continue
        for ch in ch_list:
            wav = os.path.join(audio_dir, f"{tag}_{ch}.wav")
            tg = os.path.join(tg_dir, f"{tag}_{ch}.TextGrid")
            if not os.path.exists(wav) or not os.path.exists(tg):
                print(f"Incomplete channel row for: {tag}/{ch}")
                continue
            if tag in clinician_1_checklist:
                clinician = "clinician_1"
            elif tag in clinician_2_checklist:
                clinician = "clinician_2"
            else:
                clinician = "not found"
            esl_num = esl_dict[tag][-1]
            esl = "esl" if esl_num == 1 else "en"
            row = {
                "consultation_id": tag,
                "channel": ch,
                "audio": wav,
                "textgrid": tg,
                "doctor_textgrid": os.path.join(tg_dir, f"{tag}_doctor.TextGrid"),
                "patient_textgrid": os.path.join(tg_dir, f"{tag}_patient.TextGrid"),
                "clinician": clinician,
                "accent": esl,
            }
            data.append(row)
    return pd.DataFrame(data)


def mix_primock_audio(primock_dir, esl_dict):
    data = []
    new_wd = os.path.join(primock_dir, 'scripts')
    # mix patient and clinician audio to a new 'output' dir which will contain the mixed audio files
    with working_directory(new_wd):
        subprocess.run(["bash", f"{new_wd}/mix_audio.sh"], check=True)
        subprocess.run([
                        "python", 
                        f"{new_wd}/textgrid_to_transcript.py", 
                        "--transcript_path", os.path.join(primock_dir, 'transcripts'),
                        "--output_path", os.path.join(primock_dir, 'transcripts_combined')
                    ], check=True)
    audio_dir = os.path.join(primock_dir, "output")
    tg_dir = os.path.join(primock_dir, "transcripts")
    transcript_dir = os.path.join(primock_dir, "transcripts_combined")
    audio_files = ds.get_file_list('.wav', audio_dir,)  # get a list of audio files
    clinician_1_checklist, clinician_2_checklist = get_clinician_sessions(primock_dir)
    for audio_path in sorted(audio_files):
        tag = Path(audio_path).stem
        # NOTE: clinician annotations are not complete in the dataset. Code has been left in incase it is useful.
        if tag in clinician_1_checklist:
            clinician='clinician_1'
        elif tag in clinician_2_checklist:
            clinician='clinician_2'
        else:
            clinician='not found'
        dr_tg = os.path.join(tg_dir, f"{tag}_doctor.TextGrid")
        pt_tg = os.path.join(tg_dir, f"{tag}_patient.TextGrid")
        transcript = os.path.join(transcript_dir, f"{tag}.txt")  # get corresponding transcript file
        if os.path.exists(dr_tg) and os.path.exists(pt_tg) and os.path.exists(transcript):
            esl_num = esl_dict[tag][-1]    # esl annotations are added to metadata. Modify the primock_esl.yaml in the repo root as required.
            if esl_num == 1:
                esl = 'esl'
            else:
                esl = 'en'
            data.append({
                "audio": audio_path,
                "doctor_textgrid": dr_tg,
                "patient_textgrid": pt_tg,
                "clinician": clinician,
                "transcript_file": transcript,
                'accent': esl,
            })
        else:
            print(f'Incomplete transcripts for: {audio_path}')
    return pd.DataFrame(data)
	# patient_textgrid


def main(dataset_dir, config_path, dict_path, output_dir, channel="both"):
    # files were annotated as esl or en as this metadata does not exist in the dataset, these labels are included in the below dict and added to  the manifest metadata
    esl_dict = ds.load_yaml(dict_path)
    configs = ds.load_yaml(config_path)
    d_configs = configs['dataset']
    OUT = os.path.join(output_dir, 'datasets')
    os.makedirs(OUT, exist_ok=True)
    primock_dir = os.path.join(dataset_dir,'PriMock57')
    check_primock57(primock_dir, output_dir)
    channel = (channel or "both").lower()
    if channel == "mixed":
        df = mix_primock_audio(primock_dir, esl_dict)
    else:
        if channel not in {"patient", "doctor", "both"}:
            raise SystemExit(f"invalid --channel {channel!r}; use patient|doctor|both|mixed")
        df = build_channel_manifest(primock_dir, esl_dict, channel)
    print('Pre-processing transcripts...')
    # Turn-bounded segments for segment-aware NER; flat label for WER (unchanged join).
    if "textgrid" in df.columns:
        df['label_segments'] = df['textgrid'].progress_apply(segments_from_textgrid)
        df['label'] = df['textgrid'].progress_apply(
            clean_transcript_from_textgrid, d_configs=d_configs
        )
    else:
        df['label_segments'] = df['transcript_file'].progress_apply(primock_transcript_segments)
        df['label'] = df['transcript_file'].progress_apply(clean_transcript_primock, d_configs=d_configs)
    Processor = ds.Audio_Processor(
        df,
        OUT,
        'primock57',
        target_SR=configs['sampling_rate'],
        batch_size=d_configs['batch_size'],
        d_configs=d_configs,
    )



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("dataset_dir", type=str, help="path where datasets are saved. If the dataset dirs don't exist, they will be saved here") 
    parser.add_argument("--config_path", type=str, default="./configs.yaml", help="where the config.yaml is saved") 
    parser.add_argument("--dict_path", type=str, default="./primock_esl.yaml", help="where the esl .json is saved") 
    parser.add_argument("--output_dir", type=str, help="output directory") 
    parser.add_argument(
        "--channel",
        type=str,
        default="both",
        choices=["patient", "doctor", "both", "mixed"],
        help="patient|doctor|both = per-channel WAVs; mixed = Wing SoX doctor+patient mix",
    )


    args = parser.parse_args()

    main(args.dataset_dir, args.config_path, args.dict_path, args.output_dir, channel=args.channel)