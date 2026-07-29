import os
import pandas as pd
import argparse
import dataset_prepare.custom_dataset as ds
import evaluate
import jiwer
from whisper_normalizer.basic import BasicTextNormalizer
import spacy
from scispacy.linking import EntityLinker
from tqdm import tqdm
from collections import Counter
from pathlib import Path
import ast
import pathlib
import json
import gc



def calc_mc_wer(mc_df):
    '''
    calculate MC-WER
    '''
    def transform_units(text):
        """Converts 'term 1, term 2' to 'term_1 term_2'"""
        if pd.isna(text) or str(text).strip() == "":
            return ""
        # Replace spaces inside terms with underscores, join with spaces
        units = [t.strip().replace(" ", "_").lower() for t in str(text).split(",") if t.strip()]
        return " ".join(units)

    # required_cols = ['med_terms', 'diseases', 'medications', 'procedures',
    #                  'pred_med_terms', 'pred_diseases', 'pred_medications', 'pred_procedures']
    # missing = [c for c in required_cols if c not in mc_df.columns]
    # if missing:
    #     print(f"Missing columns: {missing}")
    #     return []
    # Define TUI groups
    GROUPS = {
        "diseases": {"T033", "T047", "T184", "T191"},
        "medications": {"T121", "T195", "T200"},
        "procedures": {"T058", "T060", "T061"}
    }

    results = []
    for concept in ['med_terms', *GROUPS]:
        gt_col = concept
        pred_col = f"pred_{concept}"
        refs = mc_df[gt_col].apply(transform_units).tolist()
        preds = mc_df[pred_col].apply(transform_units).tolist()
        overall_wer = jiwer.wer(refs, preds)

        pos_mask = mc_df[gt_col].fillna("").str.strip() != ""
        pos_refs = [r for r, m in zip(refs, pos_mask) if m]
        pos_preds = [p for p, m in zip(preds, pos_mask) if m]
        
        pos_wer = jiwer.wer(pos_refs, pos_preds) if pos_refs else 0

        neg_mask = ~pos_mask
        neg_refs = [r for r, m in zip(refs, neg_mask) if m]
        neg_preds = [p for p, m in zip(preds, neg_mask) if m]
        total_hallucinations = sum(len(p.split()) for p in neg_preds if p.strip())

        neg_wer = jiwer.wer(neg_refs, neg_preds) if neg_refs else 0

        results.append({
            "Concept": concept,
            "Overall WER": round(overall_wer, 4),
            # "Positive WER (Extraction)": round(pos_wer, 4),
            # "Negative Hallucinations (Count)": total_hallucinations,
            # "Negative WER": round(neg_wer, 4),
            # "Positive Samples": sum(pos_mask),
            # "Negative Samples": sum(neg_mask)
        })

    return results


    

def calculate_metrics(df, res_col='norm_pred'):
    '''
    calculate WER and MC-WER
    '''
    preds = df[res_col].tolist() 
    refs = df['label'].tolist()
    refs = [str(r) if pd.notnull(r) else "" for r in refs]
    preds = [str(p) if pd.notnull(p) else "" for p in preds]
    # WER & CER
    wer_score = jiwer.wer(refs, preds)
    cer_score = jiwer.cer(refs, preds)
    # MC-WER
    mc_score = calc_mc_wer(df)
    return wer_score, cer_score, mc_score


def calc_dataset(df_o, dataset_name, res_col='norm_pred', target_cols=None, d_configs=None):
    def make_wer_dict(df, res_col='norm_pred'):
        wer, cer, mc_res = calculate_metrics(df, res_col)
        wer_dict = {
                'wer': wer,
                'cer': cer,
                'mc_result': mc_res,
                }
        return wer_dict
    # check if MC terms have already been processed, if not do so and TextNormalizer to match references.
    if 'pred_med_terms' in df_o.columns:
        df = df_o.copy()
        print('Medical concept tags already exist, skipping')
    else:
        # df_o.loc[:, 'norm_pred'] = [normalizer(str(text)) if pd.notnull(text) else "" for text in df_o[res_col]]
        stats, df = ds.get_medical_term_stats(
            df_o.copy(),
            nlp=nlp,
            linker=linker,
            source_column='norm_pred',
            column_prefix='pred_',
            batch_size=4,
            d_configs=d_configs,
        )
    wer_dict = make_wer_dict(df, res_col='norm_pred')
    if target_cols:
        for target_col in target_cols:
            for value, sub_df in df.groupby(target_col):
                wer, cer, mc_res = calculate_metrics(sub_df)
                wer_dict[f"{target_col}_{value}_wer"] = wer
                wer_dict[f"{target_col}_{value}_cer"] = cer
                wer_dict[f"{target_col}_{value}_mc"] = mc_res
    return wer_dict, df
    


def check_csv(csv, configs):
    '''
    check if 'norm_pred' column exists, if not normalise transcriptions under 'prediction column' as per configs.
    '''
    d_configs = configs['dataset']
    df = pd.read_csv(csv).copy()
    # print(df.isnull().sum())
    df.loc[:, 'prediction'] = df['prediction'].fillna("").astype(str)
    if 'norm_pred' not in df.columns or df['prediction'].isnull().any():
        print("Normalizing prediction column...")
        df.loc[:, 'norm_pred'] = df['prediction'].apply(
                lambda x: ds.pre_process_transcript(
                    text=x,
                    d_configs=d_configs,
                ) if isinstance(x, str) else x
            )
    else:
        print("norm_pred column already exists. Skipping.")
    df.to_csv(csv, index=False)
    return df

        

# columns in .csv manifest data to groupby for results. Can add your own datasets and metadata columns as key:value.
DATASET_MAP = {'TORGO': ['corpus', 'intelligibility'],
               'SPMIR': ['code'],
               'MSEABI': ['dialect'],
               'ESLTTS': ['esl'],
               'DIAC': ['combined_condition'],
               'dataset-depression': ['depression'],
               'primock57': ['accent']
              }
    
    
nlp = spacy.load("en_core_sci_lg")
nlp.add_pipe("scispacy_linker", config={"resolve_abbreviations": False, "linker_name": "umls"})
linker = nlp.get_pipe("scispacy_linker")
def main(dataset_dir, config_path, results_dir, output_dir):
    normalizer = BasicTextNormalizer()  
    configs = ds.load_yaml(config_path)   # load configs
    d_configs = configs['dataset']

    folder_name = ds.get_results_dir(configs)  # get folder name from config keys
    if results_dir is not None:
        RESULTS_DIR = results_dir
    else:
        RESULTS_DIR = os.path.join(output_dir, 'ASR_results',  folder_name)
    print('Searching for csvs in: ', RESULTS_DIR)
    results_files = ds.get_file_list('.csv', RESULTS_DIR, recursive=True)
    print(f"{len(results_files)} found.")
    data = []
    mc_data = []
    for csv in results_files:
        print(csv)
        if any(pattern in csv for pattern in ['results_df.csv', 'results_mc_df', 'semantic.csv', 'F1.csv', 'medasrchunk']):
            continue
        df = check_csv(csv, configs)

        # get dataset and model from filename.
        tag = str(Path(csv).stem)
        dataset = tag.split('_')[0]
        model = tag.split('_')[-1]

        wer_dict, df = calc_dataset(df, dataset, res_col='norm_pred', target_cols=DATASET_MAP[dataset], d_configs=d_configs)
        df.to_csv(csv, index=False)
        print(wer_dict)
        data.append({
            'Dataset': dataset,
            'Model': model,
            'result': f"{wer_dict['wer']* 100:.2f} / {wer_dict['cer']* 100:.2f}"
                    })
        mc_data.append({
            'Dataset': dataset,
            'Model': model,
            'result': f"{wer_dict['mc_result'][0]['Overall WER']* 100:.2f}"
                    })
        if dataset in DATASET_MAP:
            for col in DATASET_MAP[dataset]:
                for p in df[col].unique().tolist():
                    tag = f"{col}_{p}"
                    data.append({
                        'Dataset': tag,
                        'Model': model,
                        'result': f"{wer_dict[f'{tag}_wer']* 100:.2f} / {wer_dict[f'{tag}_cer']* 100:.2f}"
                                })
                    mc_data.append({
                        'Dataset': tag,
                        'Model': model,
                        'result': f"{wer_dict[f'{tag}_mc'][0]['Overall WER']* 100:.2f}"
                                })
        else:
            print("No matching dataset found in file path.")
        del df
        if 'wer_dict' in locals():
            del wer_dict
        gc.collect()

    # make results .csv files.
    results_df = pd.DataFrame(data)
    df_matrix = results_df.pivot(index='Dataset', columns='Model', values='result')
    df_matrix = df_matrix.reset_index()
    OUT = os.path.join(output_dir, 'ASR_results', folder_name, 'results')
    os.makedirs(OUT, exist_ok=True)
    df_matrix.to_csv(os.path.join(OUT, 'results_df.csv'), index=False)
    
    results_df = pd.DataFrame(mc_data)
    df_matrix = results_df.pivot(index='Dataset', columns='Model', values='result')
    df_matrix = df_matrix.reset_index()
    df_matrix.to_csv(os.path.join(OUT, 'results_mc_df.csv'), index=False)




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("dataset_dir", type=str, help="path where datasets are saved. If the dataset dirs don't exist, they will be saved here") 
    parser.add_argument("--config_path", type=str, default="./configs.yaml", help="where the config.yaml is saved") 
    parser.add_argument("--results_dir", default=None, type=str, help="specify the results dir where ASR inference csvs are saved") 
    parser.add_argument("--output_dir", type=str, help="output directory") 


    args = parser.parse_args()

    main(args.dataset_dir,  args.config_path, args.results_dir, args.output_dir)