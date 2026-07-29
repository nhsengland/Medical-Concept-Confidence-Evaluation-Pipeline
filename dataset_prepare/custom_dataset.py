import os
import re
import sys
import string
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
import soundfile as sf 
import scispacy
import spacy
from scispacy.linking import EntityLinker
from collections import Counter
from whisper_normalizer.basic import BasicTextNormalizer
import logging
import warnings
from nemo_text_processing.inverse_text_normalization.inverse_normalize import InverseNormalizer
from nemo_text_processing.text_normalization.normalize import Normalizer
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("PyRuSH").setLevel(logging.WARNING)


def get_file_list(extension, file_dir, recursive=True):
    '''
    Returns a list of all files with the specified extension.
    '''
    file_dir = os.path.expanduser(file_dir)
    if isinstance(extension, str):
        extensions = [extension]
    else:
        extensions = extension
    file_list = []
    for ext_item in extensions:
        ext = ext_item.lstrip('.')
        pattern = os.path.join(file_dir, f"**/*.{ext}")
        file_list.extend(glob.glob(pattern, recursive=recursive))
    print(f"Total {extension} files found: {len(file_list)}")
    return file_list

def get_results_dir(configs):
    '''
    Function to create processed_audio/results dir name depending on audio processing configs
    '''
    audio_cfg = configs.get('audio_processing', {})
    d_cfg = audio_cfg.get('denoise', {})
    if d_cfg.get('enabled'):
        denoise_name = str(d_cfg.get('method', 'unknown')).lower()
    else:
        denoise_name = "no_denoise"

    v_cfg = audio_cfg.get('vad', {})
    if v_cfg.get('enabled'):
        method = str(v_cfg.get('method', 'silero')).lower()
        mode = str(v_cfg.get('mode', 'filter')).lower()
        vad_name = f"{method}_{mode}"
    else:
        vad_name = "no_vad"
    n_cfg = audio_cfg.get('normalisation', {})
    if n_cfg.get('enabled'):
        norm_name = str(n_cfg.get('method', 'unknown')).lower()
    else:
        norm_name = "no_norm"
    folder_name = f"{denoise_name}_{vad_name}_{norm_name}"
    return folder_name
    
def load_yaml(yaml_file):
    '''
    Load a .yaml file
    '''
    try:
        with open(yaml_file, "r") as file:
            config = yaml.safe_load(file)
        return config
    except FileNotFoundError:
        print(f"Error: The file {yaml_file} was not found.")
        return {}
    except yaml.YAMLError as e:
        print(f"Error parsing YAML file: {e}")
        return {}

def _remove_dysfluencies(text):
    '''
    remove filter words from a text
    '''
    # filler words determined by manual evaluation of project datasets, modify as requried.
    filter_words = {'um', 'uh', 'ohh', 'mmm', 'oh', 'ah', 'eh', 'erm'}
    # match filter words (as whole words (\b))
    pattern = r'\b(' + '|'.join(filter_words) + r')\b'
    text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

itn = InverseNormalizer(lang='en')
tn = Normalizer(lang='en', input_case='cased')
normalizer = BasicTextNormalizer()  

try:
    from whisper_normalizer.english import EnglishSpellingNormalizer
    _spelling_mapping = EnglishSpellingNormalizer().mapping  # british -> american
except Exception:
    _spelling_mapping = {}

_WORD_RE = re.compile(r"[A-Za-z]+")

def _normalise_english_spelling(text):
    '''
    Unify UK->US spelling word-by-word (whisper english.json mapping),
    punctuation-robust so it also works on NER input that keeps punctuation.
    '''
    def _map(m):
        word = m.group(0)
        repl = _spelling_mapping.get(word.lower())
        if repl is None:
            return word
        if word.isupper():
            return repl.upper()
        if word[0].isupper():
            return repl.capitalize()
        return repl
    return _WORD_RE.sub(_map, text)

def chunk_text(text, max_chars=800):
    """
    Split itn sentences into chunks for inverse text normalisation by max character length. Some predictions for some datasets 
    were too long/lacked puncuation for itn.split_text_into_sentences and therefore this method was more consistent.
    """
    sentences = itn.split_text_into_sentences(text)
    chunks = []
    for sentence in sentences:
        if len(sentence) <= max_chars:
            chunks.append(sentence)
        else:  # split sentence
            words = sentence.split()
            current = []
            current_len = 0
            for word in words:
                if current_len + len(word) + 1 > max_chars and current:
                    chunks.append(" ".join(current))
                    current = [word]
                    current_len = len(word)
                else:
                    current.append(word)
                    current_len += len(word) + 1
            if current:
                chunks.append(" ".join(current))
    return chunks

def pre_process_transcript(text, d_configs=None):
    '''
    normalise transcripts as per config toggles.
    '''
    if d_configs is None:
        d_configs = {}
    
    if d_configs.get('remove_dysfluencies'):
        text = _remove_dysfluencies(text)
    if d_configs.get('english_spelling_normalisation'):
        text = _normalise_english_spelling(text)  # UK -> US, symmetric ref/hyp
    if d_configs.get('nemo_text_normalisation', {}).get('enabled'):
        chunks = chunk_text(text, max_chars=800)
        if d_configs.get('nemo_text_normalisation', {}).get('inverse'):
            normalized = itn.inverse_normalize_list(chunks, verbose=False)
        else:
            normalized = tn.normalize_list(chunks, verbose=False)
        text = " ".join(normalized)
    if d_configs.get('remove_hyphen'):
        text = re.sub(r'[‑–—-]', ' ', text)
    if d_configs.get('lowercase'):
        text = text.lower()
    if d_configs.get('remove_punctuation'):
        text = re.sub(r"[‘’'´`]", "", text)
        other_punct = string.punctuation.replace("'", "")
        punct_pattern = f"[{re.escape(other_punct)}]"
        text = re.sub(punct_pattern, ' ', text)
        text = re.sub(r'\s+', ' ', text).strip() # remove multiple white space  
    if d_configs.get('basictextnormalizer'):
        text = normalizer(text) # basic text normaliser
    return text


def get_medical_term_stats(
    df,
    nlp,
    linker,
    source_column="label",
    column_prefix="",
    batch_size=4,
    score_threshold=0.70,
    source_segments_column=None,
    segment_aware=True,
    d_configs=None,
):
    """Extract UMLS-linked medical terms from transcript rows.

    When ``segment_aware`` is True (default) and ``source_segments_column`` is set,
    NER runs per utterance/sentence with punctuation preserved instead of on one
    flat BasicTextNormalizer string. Set ``segment_aware=False`` to reproduce the
    original whole-transcript behaviour (for regression comparison).
    """
    from dataset_prepare import medical_ner as mner

    GROUPS = mner.TUI_GROUPS
    term_storage = {cat: [] for cat in GROUPS}
    all_terms = []

    med_terms_col = f"{column_prefix}med_terms"
    diseases_col = f"{column_prefix}diseases"
    medications_col = f"{column_prefix}medications"
    procedures_col = f"{column_prefix}procedures"

    df[med_terms_col] = ""
    df[diseases_col] = ""
    df[medications_col] = ""
    df[procedures_col] = ""

    use_segments = segment_aware and source_segments_column and source_segments_column in df.columns
    mode = "segment-aware" if use_segments else ("flat" if segment_aware else "flat-legacy")
    print(f"Checking medical terms ({mode})...")

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        row_entities = {
            "med_terms": [],
            "diseases": [],
            "medications": [],
            "procedures": [],
        }
        if use_segments:
            segments = row[source_segments_column]
            if isinstance(segments, str):
                segments = [s for s in segments.split("\n") if s.strip()]
            med_terms, by_cat, _ = mner.collect_entities_from_segments(
                nlp,
                linker,
                list(segments),
                d_configs,
                score_threshold=score_threshold,
            )
            row_entities["med_terms"] = med_terms
            for cat in GROUPS:
                row_entities[cat] = by_cat[cat]
        elif segment_aware:
            text = str(row[source_column])
            segments = mner.split_sentences(text)
            med_terms, by_cat, _ = mner.collect_entities_from_segments(
                nlp,
                linker,
                segments,
                d_configs,
                score_threshold=score_threshold,
            )
            row_entities["med_terms"] = med_terms
            for cat in GROUPS:
                row_entities[cat] = by_cat[cat]
        else:
            text = str(row[source_column])
            doc = nlp(text)
            for entity in doc.ents:
                matched = mner._entity_passes_filter(entity, linker, score_threshold)
                if not matched:
                    continue
                term_text, group_name = matched
                term_storage[group_name].append(term_text)
                row_entities[group_name].append(term_text)
                row_entities["med_terms"].append(term_text)

        for term in row_entities["med_terms"]:
            all_terms.append(term)
        for cat in GROUPS:
            term_storage[cat].extend(row_entities[cat])

        df.at[idx, med_terms_col] = ", ".join(row_entities["med_terms"])
        df.at[idx, diseases_col] = ", ".join(row_entities["diseases"])
        df.at[idx, medications_col] = ", ".join(row_entities["medications"])
        df.at[idx, procedures_col] = ", ".join(row_entities["procedures"])

    stats = mner.stats_from_terms(all_terms, term_storage)
    return stats, df


class Audio_Processor():
    def __init__(self, csv, output_dir, dataset_name, DURATION_MIN=0.4, DURATION_MAX = None, text_file = [],
                 target_SR=16000, medical_terms = True,batch_size=4, d_configs=None):
        self.csv = csv
        self.output_dir = output_dir
        self.dataset_name = dataset_name
        self.DURATION_MIN=DURATION_MIN
        self.DURATION_MAX=DURATION_MAX
        self.target_SR = target_SR
        self.medical_terms = medical_terms
        self.batch_size = batch_size
        self.d_configs = d_configs
        self.nlp = spacy.load("en_core_sci_lg")
        self.nlp.add_pipe("scispacy_linker", config={"resolve_abbreviations": False, "linker_name": "umls"})
        self.linker = self.nlp.get_pipe("scispacy_linker")
        self.total_files = len(csv)
        self.corrupt_files = []
        self.text_file = text_file
        self.checked_csv = self.check_audio(self.csv, self.DURATION_MIN, self.DURATION_MAX, self.target_SR)
        self.checked_csv.to_csv(os.path.join(self.output_dir, f"{self.dataset_name}.csv"),index=False)
        self.report_file = self.analyse_csv(self.checked_csv, self.output_dir, self.dataset_name, 
                                            medical_terms = self.medical_terms, batch_size=self.batch_size)


    def check_audio(self, csv, DURATION_MIN, DURATION_MAX, target_SR):
        '''
        Check audio, and filter by specified min and max duration.
        '''
        DURATION_MIN = float(DURATION_MIN)
        if DURATION_MAX is not None:
            DURATION_MAX = float(DURATION_MAX)
        corrupt_files = []
        total_files = len(csv)
        print('Total files to check: ', self.total_files)
        print(f'Removing audio files with <{DURATION_MIN} and >{DURATION_MAX} duration. Checking sampling rate(={target_SR/1000}kHz). Checking for corrupt and empty audio files..')
        progress_bar = tqdm(total=total_files)
        for index, row in csv.iterrows():
            audio = row['audio']
            progress_bar.set_description(f"Checking {os.path.basename(audio)}")
            if not os.path.exists(audio):
                self.text_file.append(f"{audio}|{row['label']}|file not found")
                corrupt_files.append(index)
                continue
            if os.path.getsize(audio) == 0:
                self.text_file.append(f"{audio}|{row['label']}|empty file")
                corrupt_files.append(index)
                continue
            try:
                y, sr = librosa.load(audio, sr=target_SR)
                duration = librosa.get_duration(y=y, sr=sr)
                csv.at[index, 'duration'] = duration
                if duration < DURATION_MIN:
                    self.text_file.append(f"{audio}|{row['label']}|<{DURATION_MIN} duration")
                    corrupt_files.append(index)
                    continue
                if DURATION_MAX and duration > DURATION_MAX:
                    self.text_file.append(f"{audio}|{row['label']}|>{DURATION_MAX} duration")
                    corrupt_files.append(index)
                    continue
                new_path = os.path.splitext(audio)[0] + ".wav"
                sf.write(new_path, y, target_SR)
                if audio != new_path:
                    os.remove(audio)
                csv.at[index, 'audio'] = new_path
            except Exception as e:
                corrupt_files.append(index)
                self.text_file.append(f"{audio}|{row['label']}|{str(e)}")
            progress_bar.update(1)
        progress_bar.close()
        checked_csv = csv.drop(corrupt_files)
        return checked_csv

    
    def analyse_csv(self,df, output_dir, dataset_name, medical_terms=True, batch_size=4):
        '''
        Create summary files including number of audio files, unique labels, and audio/transcripts pairs omitted from preprocessed dataset
        '''
        print('creating .txt summaries...\n')
        
        all_words = " ".join(df.label.astype(str)).split()
        unique_words = set(all_words)
        num_unique_words = len(unique_words)
        total_duration = df['duration'].sum()
        report_file = []
        report_file.append(f"Total number of audio files: {len(df)}")
        report_file.append(f"Total duration: {total_duration/3600:.2f} hours")
        report_file.append(f"Unique labels: {len(df.label.unique())}\n")
        report_file.append(f"Unique words in vocabulary: {num_unique_words}\n")
        interest_cols = ['corpus', 'speaker', 'code', 'dialect', 'esl', 'depression', 'combined_condition']
        for col in interest_cols:
            if col in df.columns:
                report_file.append(f"--- Statistics for {col.upper()} ---")
                for value in df[col].dropna().unique():
                    sub_data = df[df[col] == value]
                    sub_duration = sub_data['duration'].sum()
                    line = f"Number of audio files in {value}: {len(sub_data)}"
                    if col == 'speaker' and 'label' in sub_data.columns:
                        line += f", unique labels: {sub_data['label'].nunique()}"
                    # report_file.append(f"Number of audio files in {value}: {len(sub_data)}")
                    report_file.append(line)
                    report_file.append(f"Total duration in {value}: {sub_duration/3600:.2f} hours")
                report_file.append('\n')
        
        total_files = 0
        reason_counts = {}
        for item in self.text_file:
            total_files+=1
            parts = item.strip().split('|')
            reason = parts[-1]
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

        # summary of medical concept terms
        if medical_terms:
            seg_col = "label_segments" if "label_segments" in df.columns else None
            stats, df = get_medical_term_stats(
                df.copy(),
                nlp=self.nlp,
                linker=self.linker,
                batch_size=batch_size,
                source_segments_column=seg_col,
                d_configs=self.d_configs,
            )
            df.to_csv(os.path.join(self.output_dir, f"{self.dataset_name}.csv"), index=False)
            report_file.append(f"Total medical terms found: {stats['total_count']}")
            report_file.append(f"Unique medical terms: {len(stats['unique_terms'])}")
            with open(os.path.join(output_dir, f'{dataset_name}_unique_medical_words.txt'), 'w') as file:
                for item in stats['unique_terms']:
                    file.write(f"{item}\n")
            for category, counter in stats['by_category'].items():
                unique_cat_count = len(counter)
                report_file.append(f"{category}: {unique_cat_count}")
                # with open(os.path.join(output_dir, f'{dataset_name}_{category}_uq_medical_words.txt'), 'w') as file:
                #     for term in sorted(counter.keys()): 
                #         file.write(f"{term}\n")
            
        # dataset report summary
        report_file.append(f"\nTotal number of audio files removed: {total_files}")
        for reason, count in reason_counts.items():
            report_file.append(f"{reason}: {count}")
        with open(os.path.join(output_dir, f'{dataset_name}_report.txt'), 'w') as file:
            for item in report_file:
                file.write(f"{item}\n")    
        with open(os.path.join(output_dir, f'{dataset_name}_unique_labels.txt'), 'w') as file:
            for item in df.label.unique():
                file.write(f"{item}\n")
        with open(os.path.join(output_dir, f'{dataset_name}_unique_words.txt'), 'w') as file:
                for item in unique_words:
                    file.write(f"{item}\n")
        with open(os.path.join(output_dir, f'{dataset_name}_removed.txt'), 'w') as file:
            for item in self.text_file:
                file.write(f"{item}\n")
        return report_file