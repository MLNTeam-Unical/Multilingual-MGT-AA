#adapted from https://github.com/mbzuai-nlp/SemEval2024-task8/blob/main/subtaskB/baseline/transformer_baseline.py
#Yuxia Wang, Jonibek Mansurov, Petar Ivanov, Jinyan Su, Artem Shelmanov, Akim Tsvigun, Osama Mohammed Afzal, Tarek Mahmoud, Giovanni Puccetti, and Thomas Arnold. 2024. SemEval-2024 Task 8: Multidomain, Multimodel and Multilingual Machine-Generated Text Detection. In Proceedings of the 18th International Workshop on Semantic Evaluation (SemEval-2024), pages 2057–2079, Mexico City, Mexico. Association for Computational Linguistics.
from datasets import Dataset
import pandas as pd
import evaluate
import numpy as np
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding, AutoTokenizer, set_seed
import sys
import os
from sklearn.model_selection import train_test_split
from scipy.special import softmax
import argparse
import logging

import torch
import random
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

def preprocess_function(examples, **fn_kwargs):
    return fn_kwargs['tokenizer'](examples["text"], truncation=True, max_length=512)#


def get_data(train_path, test_path, random_seed, train_langs="all"):
    """
    function to read dataframe with columns
    """

    #train_df = pd.read_json(train_path, lines=True)
    train_df = pd.read_csv(train_path)
    train_df['label'] = train_df['multi_label']
    #test_df = pd.read_json(test_path, lines=True)
    test_df = train_df.copy() #run prediction on the whole dataset - both splits
    train_df = train_df[train_df.split == 'train'].reset_index(drop=True)
    if train_langs != "all":
      train_df = train_df[train_df.language.isin(train_langs)].reset_index(drop=True)
      if len(train_langs) > 1: train_df = train_df.groupby(['language']).apply(lambda x: x.sample(min(int(7950/len(train_langs)), len(x)), random_state = 0)).sample(frac=1., random_state = 0).reset_index(drop=True)
    
    train_df, val_df = train_test_split(train_df, test_size=0.05, stratify=train_df['label'], random_state=random_seed)
    
    return train_df, val_df, test_df

f1_metric = evaluate.load("f1")
def compute_metrics(eval_pred):

    #f1_metric = evaluate.load("f1")

    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    results = {}
    results.update(f1_metric.compute(predictions=predictions, references = labels, average="micro"))

    return results


def fine_tune(train_df, valid_df, checkpoints_path, id2label, label2id, model):

    # pandas dataframe to huggingface Dataset
    train_dataset = Dataset.from_pandas(train_df)
    valid_dataset = Dataset.from_pandas(valid_df)
    
    # get tokenizer and model from huggingface
    tokenizer = AutoTokenizer.from_pretrained(model)     # put your model here
    model = AutoModelForSequenceClassification.from_pretrained(
       model, num_labels=len(label2id), id2label=id2label, label2id=label2id    # put your model here
    )
    
    #DM added
    if tokenizer.pad_token is None:
      if tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
      else:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=32)
    try:
      model.config.pad_token_id = tokenizer.get_vocab()[tokenizer.pad_token]
    except:
      print("Warning: Exception occured while setting pad_token_id")
    
    # tokenize data for train/valid
    tokenized_train_dataset = train_dataset.map(preprocess_function, batched=True, fn_kwargs={'tokenizer': tokenizer})
    tokenized_valid_dataset = valid_dataset.map(preprocess_function, batched=True,  fn_kwargs={'tokenizer': tokenizer})
    

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


    # create Trainer 
    training_args = TrainingArguments(
        output_dir=checkpoints_path,
        learning_rate=2e-5 if 'large' not in checkpoints_path.lower() else 2e-6,
        per_device_train_batch_size=16,# if 'large' not in checkpoints_path.lower() else 4,#
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=True if ('large' in checkpoints_path.lower()) else False,#
        #logging_steps=2000 if 'large' in checkpoints_path.lower() else 500,#
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_valid_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # save best model
    best_model_path = checkpoints_path+'/best/'
    
    if not os.path.exists(best_model_path):
        os.makedirs(best_model_path)
    

    trainer.save_model(best_model_path)

metric = evaluate.load("bstrai/classification_report")
def test(test_df, model_path, id2label, label2id):
    
    # load tokenizer from saved model 
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # load best model
    model = AutoModelForSequenceClassification.from_pretrained(
       model_path, num_labels=len(label2id), id2label=id2label, label2id=label2id
    )
    
    #DM added
    if tokenizer.pad_token is None:
      if tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
      else:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=32)
    try:
      model.config.pad_token_id = tokenizer.get_vocab()[tokenizer.pad_token]
    except:
      print("Warning: Exception occured while setting pad_token_id")
            
    test_dataset = Dataset.from_pandas(test_df)

    tokenized_test_dataset = test_dataset.map(preprocess_function, batched=True,  fn_kwargs={'tokenizer': tokenizer})
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # create Trainer
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    # get logits from predictions and evaluate results using classification report
    predictions = trainer.predict(tokenized_test_dataset)
    prob_pred = softmax(predictions.predictions, axis=-1)
    preds = np.argmax(predictions.predictions, axis=-1)
    probs = [x[y] for x,y in zip(prob_pred, preds)]
    #metric = evaluate.load("bstrai/classification_report")
    #results = metric.compute(predictions=preds, references=predictions.label_ids)
    results = None
    try:
      results = metric.compute(predictions=preds, references=predictions.label_ids)
    except:
      pass
    
    # return dictionary of classification report
    return results, preds, probs, prob_pred


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file_path", "-tr", required=True, help="Path to the train file.", type=str)
    parser.add_argument("--test_file_path", "-t", required=True, help="Path to the test file.", type=str)
    parser.add_argument("--subtask", "-sb", required=True, help="Subtask (A or B).", type=str, choices=['A', 'B'])
    parser.add_argument("--model", "-m", required=True, help="Transformer to train and test", type=str)
    parser.add_argument("--prediction_file_path", "-p", required=True, help="Path where to save the prediction file.", type=str)
    parser.add_argument("--train_languages", "-tl", required=False, help="Languages to be used for training, e.g. ru.", default='all', type=str, choices=['en', 'es', 'ru', 'en,es,ru', 'all'])

    args = parser.parse_args()

    random_seed = 0
    train_path =  args.train_file_path # For example 'subtaskA_train_multilingual.jsonl'
    test_path =  args.test_file_path # For example 'subtaskA_test_multilingual.jsonl'
    model =  args.model # For example 'xlm-roberta-base'
    subtask =  args.subtask # For example 'A'
    prediction_path = args.prediction_file_path # For example subtaskB_predictions.jsonl
    train_langs = args.train_languages
    
    if train_langs != "all": train_langs = train_langs.replace(' ', '').split(',')
    train_langs_id = "" if args.train_languages == "all" else "_" + args.train_languages.replace(' ', '').replace(',', '-')

    #if not os.path.exists(train_path):
    #    logging.error("File doesnt exists: {}".format(train_path))
    #    raise ValueError("File doesnt exists: {}".format(train_path))
    
    #if not os.path.exists(test_path):
    #    logging.error("File doesnt exists: {}".format(train_path))
    #    raise ValueError("File doesnt exists: {}".format(train_path))
    

    if subtask == 'A':
        id2label = {0: "human", 1: "machine"}
        label2id = {"human": 0, "machine": 1}
    elif subtask == 'B':
        id2label = {0: 'human', 1: 'chatGPT', 2: 'cohere', 3: 'davinci', 4: 'bloomz', 5: 'dolly'}
        label2id = {'human': 0, 'chatGPT': 1,'cohere': 2, 'davinci': 3, 'bloomz': 4, 'dolly': 5}
    else:
        logging.error("Wrong subtask: {}. It should be A or B".format(train_path))
        raise ValueError("Wrong subtask: {}. It should be A or B".format(train_path))

    set_seed(random_seed)

    #get data for train/dev/test sets
    train_df, valid_df, test_df = get_data(train_path, test_path, random_seed, train_langs)
    print(train_df.label.value_counts())
    
    #id2label = dict(enumerate(train_df.label.unique()))
    id2label = {0: 'opt-iml-max-30b', 1: 'Llama-2-70b-chat-hf', 2: 'gpt-3.5-turbo-0125', 3: 'human', 4: 'v5-Eagle-7B-HF', 5: 'Mistral-7B-Instruct-v0.2', 6: 'vicuna-13b', 7: 'aya-101'}
    label2id = {v: k for k, v in id2label.items()}
    train_df['label'] = [label2id[x] for x in train_df['label']]
    valid_df['label'] = [label2id[x] for x in valid_df['label']]
    test_df['label'] = [label2id[x] for x in test_df['label']]
    
    #train_df.to_csv(f'train{train_langs_id}.csv.gz', index=False)
    #valid_df.to_csv(f'val{train_langs_id}.csv.gz', index=False)
    #sys.exit(0)
    
    # train detector model
    fine_tune(train_df, valid_df, f"models/{model}{train_langs_id}", id2label, label2id, model)

    # test detector model
    if 'label' not in test_df.columns: test_df['label'] = 0
    results, predictions, probs, class_prob = test(test_df[['text', 'label']], f"models/{model}{train_langs_id}/best/", id2label, label2id)
    
    logging.info(results)
    #predictions_df = pd.DataFrame({'id': test_df['id'], 'label': predictions})
    #predictions_df.to_json(prediction_path, lines=True, orient='records')
    
    if "id" not in test_df.columns:
        test_df['id'] = test_df.index
    predictions_df = pd.DataFrame({'id': test_df['id'], 'label': predictions, 'probs': probs})
    for i in range(0, class_prob.shape[1]):
      predictions_df[f'{i}_probs'] = class_prob[:,i]
    predictions_df.to_csv(prediction_path, index=False)
    #predictions_df[['id','label']].to_json(prediction_path.split('.csv')[0] + '.jsonl', lines=True, orient='records')
