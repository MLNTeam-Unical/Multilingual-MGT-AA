# Libraries
import os
os.environ["TOKENIZERS_PARALLELISM"]="true"
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
import pandas as pd
from pandarallel import pandarallel
import json
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from model2 import EmbBERTa
from utils import TextDataset, collate_fn, encode, compute_centroids, classify_by_distance
from data import MULTITUDE, MULTITUDE_EN_ES_RU, MULTITUDE_EN, MULTITUDE_ES, MULTITUDE_RU

tqdm.pandas()
pandarallel.initialize(progress_bar=True)
device = "cuda:0"

# Model paths and configurations
MODEL_PATHS = {
    "OTB_AA": "trained_models/FINAL_MODELS/FIXED_final_xlm_large_multiclass_150ksteps_pairmining_mAA_largerbatch_accumulation_15ksaves_delta_margin_0.05_new_16batchx8accumulation",
    "OTB_EN": "trained_models/FINAL_MODELS/final_multitude_en_xlm_large_multiclass_150ksteps_pairmining_mAA_largerbatch_accumulation_15ksaves_delta_margin_0.05_new_16batchx8accumulation",
    "OTB_ES": "trained_models/FINAL_MODELS/final_multitude_es_xlm_large_multiclass_150ksteps_pairmining_mAA_largerbatch_accumulation_15ksaves_delta_margin_0.05_new_16batchx8accumulation", 
    "OTB_RU": "trained_models/FINAL_MODELS/final_multitude_ru_xlm_large_multiclass_150ksteps_pairmining_mAA_largerbatch_accumulation_15ksaves_delta_margin_0.05_new_16batchx8accumulation",
    "OTB_ENESRU": "trained_models/FINAL_MODELS/final_multitude_en-es-ru_xlm_large_multiclass_150ksteps_pairmining_mAA_largerbatch_accumulation_15ksaves_delta_margin_0.05_new_16batchx8accumulation"
}

# Load models
MODELS = {}
for model_name, base_path in MODEL_PATHS.items():
    model_path = f"{base_path}/xlm-roberta-large/best"
    config_path = f"./{base_path}/training_config.json"
    model = EmbBERTa.from_pretrained(model_path)
    # Create class2element mapping from element2class
    model.config.class2element = {v: k for k, v in model.config.element2class.items()}
    MODELS[model_name] = {
        "model": model,
        "training_config": json.load(open(config_path))
    }

# Available datasets
DATASETS = {
    "multitude": MULTITUDE,
    "multitude_en-es-ru": MULTITUDE_EN_ES_RU, 
    "multitude_en": MULTITUDE_EN,
    "multitude_es": MULTITUDE_ES,
    "multitude_ru": MULTITUDE_RU
}

def report_np(y_true, y_pred, n_classes):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    classes = np.arange(n_classes)[None, :]
    supp = classes == y_true[:, None]
    tmp = classes == y_pred[:, None]
    hits = (tmp & supp).sum(axis=0)
    pred = tmp.sum(axis=0)
    n = y_true.shape[0]

    supp = supp.sum(axis=0)
    pred_inv = np.array([1/i if i!=0 else 0 for i in pred])
    prec = hits * pred_inv
    supp_inv = np.array([1/i if i!=0 else 0 for i in supp])
    rec = hits * supp_inv
    balanced_acc = rec.mean()
    prec_rec = prec + rec
    prec_rec_mult = 2 * prec * rec
    prec_rec_inv = np.array([1/i if i!=0 else 0 for i in prec_rec])
    f1 = prec_rec_mult * prec_rec_inv
    acc = hits.sum() / n
    stacked = np.vstack([prec, rec, f1])
    macro = stacked.mean(axis=1)
    weighted = stacked @ supp / n

    return hits, pred - hits, acc, balanced_acc, supp, prec, rec, f1 , macro, weighted

def cr(y, x, num_labels, digits=4):
    hits, nonhits, acc, balanced_acc, supp, prec, rec, f1 , macro, weighted = report_np(y, x, num_labels)
    if (num_labels == 1):
      return round(acc, digits), round(f1_score(y,x, average='weighted'), digits)
    return round(acc, digits), round(macro[2], digits)


def evaluate_models(MODELS, DATASETS):
    """Evaluate models on datasets and save results"""
    print(f"Starting evaluation of {len(MODELS)} models on {len(DATASETS)} datasets...")
    
    # Create results directory if it doesn't exist
    os.makedirs("results", exist_ok=True)
    os.makedirs("centroids", exist_ok=True)
    os.makedirs("predictions", exist_ok=True)

    # Get the common test set from the first dataset
    first_dataset = DATASETS["multitude"]["data"]
    test_data = first_dataset[first_dataset.split == "test"].copy()
    test_texts = test_data["text"].tolist()
    test_languages = test_data["language"].tolist()
    
    # Initialize results dictionary with ground truth and language
    test_results = {
        'ground_truth': [],
        'language': test_languages
    }
    
    first_ground_truth = None  # Initialize variable to store first ground truth
    
    # Evaluate each model
    for model_name, metadata in tqdm(MODELS.items()):
        print(f"\nEvaluating model: {model_name}")
        model = metadata["model"].to(device)
        model.eval()
        
        # Get dataset for training
        dataset_name = metadata["training_config"]["DATASET_NAME"]
        train_data = DATASETS[dataset_name]["data"][DATASETS[dataset_name]["data"].split == "train"]
        
        # Prepare training data
        with torch.no_grad():
            train_texts = train_data["text"].tolist()
            train_tokens = [model.tokenizer(text) for text in tqdm(train_texts, desc="Tokenizing train")]
            train_tokens = [{k: torch.tensor(v)[:model.config.max_token_len] for k,v in tokens.items()} 
                           for tokens in tqdm(train_tokens, desc="Processing train tokens")]
            
        train_id2text = {i: text for i, text in enumerate(train_texts)}
        train_id2tokens = {i: tokens for i, tokens in enumerate(train_tokens)}
        train_id2class = {i: model.config.element2class[train_data[metadata["training_config"]["TASK"]].iloc[i]]
                         for i in range(len(train_data))}

        # Create training dataset and dataloader
        train_ids = np.arange(len(train_data))
        train_dataset = TextDataset(train_ids, train_id2text, train_id2tokens, train_id2class)
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=False,
                                num_workers=32, collate_fn=collate_fn)

        # Prepare test data
        with torch.no_grad():
            test_tokens = [model.tokenizer(text) for text in tqdm(test_texts, desc="Tokenizing test")]
            test_tokens = [{k: torch.tensor(v)[:model.config.max_token_len] for k,v in tokens.items()} 
                         for tokens in tqdm(test_tokens, desc="Processing test tokens")]
            
        test_id2text = {i: text for i, text in enumerate(test_texts)}
        test_id2tokens = {i: tokens for i, tokens in enumerate(test_tokens)}
        test_id2class = {i: model.config.element2class[test_data[metadata["training_config"]["TASK"]].iloc[i]]
                        for i in range(len(test_data))}
        
        # Create test dataset and dataloader
        test_ids = np.arange(len(test_data))
        test_dataset = TextDataset(test_ids, test_id2text, test_id2tokens, test_id2class)
        test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False,
                               num_workers=32, collate_fn=collate_fn)

        # Encode data
        with torch.no_grad():
            encoded_train = encode(model, tqdm(train_loader, desc="Encoding train"), device)
            encoded_test = encode(model, tqdm(test_loader, desc="Encoding test"), device)
        
        # Compute and save centroids
        centroids = compute_centroids(encoded_train, model)
        torch.save(centroids, f"centroids/{model_name}_centroids.pt")

        # Get train predictions and metrics
        train_predictions = classify_by_distance(centroids, encoded_train)
        train_true, train_pred = train_predictions["y_true"], train_predictions["y_pred"]
        train_acc, train_macro_f1 = cr(train_true, train_pred, len(model.config.element2class))
        print(f"{model_name} train metrics - Accuracy: {train_acc:.4f}, Macro F1: {train_macro_f1:.4f}")

        # Save train results
        train_df = pd.DataFrame({
            'y_true': [model.config.class2element[y] for y in train_true],
            'y_pred': [model.config.class2element[y] for y in train_pred],
            'language': train_data['language'].tolist()
        })
        train_df.to_csv(f"predictions/{model_name}_train.csv", index=False)

        # Get test predictions and metrics
        test_predictions = classify_by_distance(centroids, encoded_test)
        test_true, test_pred = test_predictions["y_true"], test_predictions["y_pred"]
        test_acc, test_macro_f1 = cr(test_true, test_pred, len(model.config.element2class))
        print(f"{model_name} test metrics - Accuracy: {test_acc:.4f}, Macro F1: {test_macro_f1:.4f}")

        # Store and validate test ground truth
        current_ground_truth = [model.config.class2element[y] for y in test_true]
        if first_ground_truth is None:
            first_ground_truth = current_ground_truth
        else:
            # Verify that ground truth matches across all models
            assert len(first_ground_truth) == len(current_ground_truth) and all(x == y for x, y in zip(first_ground_truth, current_ground_truth)), f"Ground truth mismatch for model {model_name}"
            
        # Store test predictions
        if len(test_results['ground_truth']) == 0:  # Only add ground truth once
            test_results['ground_truth'] = current_ground_truth
        test_results[f'{model_name}_pred'] = [model.config.class2element[y] for y in test_pred]

        # Save individual test results
        test_df = pd.DataFrame({
            'y_true': current_ground_truth,
            'y_pred': [model.config.class2element[y] for y in test_pred],
            'language': test_languages
        })
        test_df.to_csv(f"predictions/{model_name}_test.csv", index=False)

        # Clear GPU memory
        torch.cuda.empty_cache()
        print("-" * 50)

    # Save combined test results
    print("\nSaving combined test results...")
    pd.DataFrame(test_results).to_csv("results/OTBDetector_test_all_models_results.csv", index=False)
    print("Evaluation complete!")

if __name__ == "__main__":
    evaluate_models(MODELS, DATASETS)