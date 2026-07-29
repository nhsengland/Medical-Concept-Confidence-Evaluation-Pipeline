import os
import pandas as pd
import argparse
import dataset_prepare.custom_dataset as ds
import evaluate
import jiwer
from sentence_transformers import SentenceTransformer, util
import torch
import torch.nn.functional as F
from tqdm import tqdm
from collections import Counter
from pathlib import Path

from bert_score import score as calculate_bertscore

    

def embedding_distance(df, model, model_name='roberta_large'):
    sentences_label = df['label'].astype(str).tolist()
    sentences_pred  = df['norm_pred'].astype(str).tolist()

    emb_label = model.encode(
        sentences_label,
        batch_size=16,
        convert_to_tensor=True,
        show_progress_bar=True
    )
    emb_pred = model.encode(
        sentences_pred,
        batch_size=16,
        convert_to_tensor=True,
        show_progress_bar=True
    )

    # Normalize
    emb_label = F.normalize(emb_label, p=2, dim=1)
    emb_pred  = F.normalize(emb_pred,  p=2, dim=1)

    sim_scores = (emb_label * emb_pred).sum(dim=1)

    df[f'{model_name}_sim'] = sim_scores.cpu().numpy()
    df[f'{model_name}_dist'] = 1 - df[f'{model_name}_sim']

    return df


def get_bertscore(df):
    """
    Calculates BERTScore F1 for a given df.
    """
    candidates = df['norm_pred'].astype(str).tolist()
    references = df['label'].astype(str).tolist()
    candidates = [c if c.strip() != "" else "." for c in candidates]
    references = [r if r.strip() != "" else "." for r in references]

    # P, R, F1
    _, _, F1 = calculate_bertscore(candidates, references, lang="en", rescale_with_baseline=True)
    
    # df['bert_score_f1'] = F1.numpy()
    df['bert_score_f1'] = F1.cpu().numpy()
    return df


    
DATASET_MAP = {'torgo': ['corpus', 'intelligibility'],
               'spmir': ['code'],
               'MSEABI': ['dialect'],
               'ESLTTS': ['esl'],
               'DIAC': ['combined_condition'],
               'primock': ['accent']
              }
    

def main(dataset_dir, config_path, results_dir, output_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = 'roberta-large-v1'   # specify model ID for embedding distance
    model = SentenceTransformer('all-roberta-large-v1', device=device)
    configs = ds.load_yaml(config_path)
    folder_name = ds.get_results_dir(configs)
    if results_dir is None:
        results_dir = os.path.join(output_dir, 'ASR_results', folder_name)

    results_files = ds.get_file_list('.csv', results_dir)
    
    print(f"{len(results_files)} found.")
    summary_list = []
    for csv in results_files:
        if 'results_df.csv' in csv or 'results_mc_df' in csv or 'semantic.csv' in csv or 'medasrchunk' in csv:
            continue

        print(csv)
        df = pd.read_csv(csv)
        if 'label' in df.columns and 'norm_pred' in df.columns:
            tag = str(Path(csv).stem)
            dataset_name = tag.split('_')[0]
            model_name = tag.split('_')[-1]
            df = embedding_distance(df, model, model_name=model_id)
            df.to_csv(csv, index=False)

            # get stats
            mean_val = df[f'{model_id}_sim'].mean()
            std_val = df[f'{model_id}_sim'].std()
            formatted_value = f"{mean_val:.2f} ± {std_val:.2f}"

            # #bert score
            b_score_df = get_bertscore(df)
            b_score = b_score_df['bert_score_f1'].mean()
            
            summary_list.append({
                'Dataset': f"{dataset_name}_Overall",
                'Model': model_name,
                'Value': formatted_value,
                'Bert_F1': b_score,
            })
            match = next((key for key in DATASET_MAP if key.lower() in csv.lower()), None)
            if match:
                for col in DATASET_MAP[match]:
                    variables = df[col].unique().tolist()
                    for variable in variables:
                        sub_df = df[df[col]==variable].copy()
                        mean_val = sub_df[f'{model_id}_sim'].mean()
                        std_val = sub_df[f'{model_id}_sim'].std()
                        formatted_value = f"{mean_val:.2f} ± {std_val:.2f}"
                        b_score = sub_df['bert_score_f1'].mean()
                        summary_list.append({
                            'Dataset': f"{dataset_name}_{variable}",
                            'Model': model_name,
                            'Value': formatted_value,
                            'Bert_F1': b_score,
                        })
                        

        else:
            print(f"Skipping {csv}: 'label' and 'norm_pred' columns not found.")
    if summary_list:
        OUT = os.path.join(output_dir, 'ASR_results', folder_name, 'semantic_results')
        os.makedirs(OUT, exist_ok=True)
        results_df = pd.DataFrame(summary_list)
        df_matrix = results_df.pivot(index='Dataset', columns='Model', values='Value')
        df_matrix = df_matrix.reset_index()
        summary_path = os.path.join(OUT, f'{model_id}_semantic.csv')
        df_matrix.to_csv(summary_path, index=False)
        print('SAVED TO: ', summary_path)


        df_matrix = results_df.pivot(index='Dataset', columns='Model', values='Bert_F1')
        df_matrix = df_matrix.reset_index()
        summary_path = os.path.join(OUT, f'{model_id}_BERT_F1.csv')
        df_matrix.to_csv(summary_path, index=False)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("dataset_dir", type=str, help="path where datasets are saved. If the dataset dirs don't exist, they will be saved here") 
    parser.add_argument("--config_path", type=str, default="./configs.yaml", help="where the config.yaml is saved") 
    parser.add_argument("--results_dir", type=str, default=None, help="specify the results dir where ASR inference csvs are saved") 
    parser.add_argument("--output_dir", type=str, help="output directory") 


    args = parser.parse_args()

    main(args.dataset_dir,  args.config_path, args.results_dir, args.output_dir)