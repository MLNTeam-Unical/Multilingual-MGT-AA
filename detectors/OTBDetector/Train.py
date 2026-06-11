# %%
import os
os.environ["TOKENIZERS_PARALLELISM"]="true"
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import umap
from sklearn.model_selection import train_test_split
from pandarallel import pandarallel
import torch.nn.functional as F
from model import *
from utils import *
import pandas as pd
import json
tqdm.pandas()
pandarallel.initialize(progress_bar=True)

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

from torch.cuda.amp import autocast, GradScaler

import sys
from data import MULTITUDE, MULTITUDE_EN_ES_RU, MULTITUDE_EN, MULTITUDE_ES, MULTITUDE_RU
from pytorch_metric_learning import losses, distances, miners
from transformers.optimization import *

# %% [markdown]
# # Parameters

# %%
BATCH_SIZE=16
MAX_SEQ_LEN=512
N_EPOCHS=None
N_STEPS=150_000 
PLOT_EVERY=15_000 
UPDATE_MARGIN_EVERY=10_000 
LR=1e-5
SMOOTH_LOSS=False
USE_SCHEDULER=True
GRADIENT_ACCUMULATION_STEPS=8 # 8 steps x 16 batch size = 128 batch size

subset_name=sys.argv[1]
TASK="class_multi"
device="cuda" 
USE_MARGIN_SCHEDULER=False
PAIR_MINING=True
ID=f"final_{subset_name}" 


MARGIN=0.05
DELTA_MARGIN=.05
MAX_MARGIN=0.95 
PRETRAINED_MODEL="FacebookAI/xlm-roberta-large" 
DATASET_NAME=subset_name  
PATH_SAVE=f"./trained_models/{DATASET_NAME}/{TASK}/{ID}"
PATH_IMAGES_TRAIN=f'{PATH_SAVE}/images/train'
PATH_IMAGES_TEST=f'{PATH_SAVE}/images/test'
PATH_IMAGES_VAL=f'{PATH_SAVE}/images/val'
PATH_MODEL=f'{PATH_SAVE}/xlm-roberta-large'
PATH_STATS=f'{PATH_SAVE}/stats.json'
LOAD_FROM_CHECKPOINT=False

CHECKPOINT=""

os.makedirs(PATH_IMAGES_TRAIN,exist_ok=True)
os.makedirs(PATH_IMAGES_TEST,exist_ok=True)
os.makedirs(PATH_IMAGES_VAL,exist_ok=True)
os.makedirs(PATH_MODEL,exist_ok=True)

training_config={
  "BATCH_SIZE":BATCH_SIZE,
  "MAX_SEQ_LEN":MAX_SEQ_LEN,
  "N_STEPS":N_STEPS,
  "N_EPOCHS":N_EPOCHS,
  "PLOT_EVERY":PLOT_EVERY,
  "UPDATE_MARGIN_EVERY":UPDATE_MARGIN_EVERY,
  "LR":LR,
  "device":device,
  "PAIR_MINING":PAIR_MINING,
  "SMOOTH_LOSS":SMOOTH_LOSS,
  "USE_SCHEDULER":USE_SCHEDULER,
  "MARGIN":MARGIN,
  "DELTA_MARGIN":DELTA_MARGIN,
  "MAX_MARGIN":MAX_MARGIN,
  "TASK":TASK,
  "DATASET_NAME":DATASET_NAME,
  "ID":ID,
  "PATH_SAVE":PATH_SAVE,
  "PATH_IMAGES_TRAIN":PATH_IMAGES_TRAIN,
  "PATH_IMAGES_TEST":PATH_IMAGES_TEST,
  "PATH_IMAGES_VAL":PATH_IMAGES_VAL,
  "PATH_MODEL":PATH_MODEL,
  "PATH_STATS":PATH_STATS,
  "LOAD_FROM_CHECKPOINT":LOAD_FROM_CHECKPOINT,
  "CHECKPOINT":CHECKPOINT if LOAD_FROM_CHECKPOINT else None,
  "PRETRAINED_MODEL":PRETRAINED_MODEL,
  "USE_MARGIN_SCHEDULER":USE_MARGIN_SCHEDULER
}
json.dump(training_config,open(f'{PATH_SAVE}/training_config.json',"w"),indent=2)
print(json.dumps(training_config,indent=2))

# %% [markdown]
# # Data loading

# %%

#loading data
DATASET={
  "multitude":MULTITUDE,
  "multitude_en-es-ru":MULTITUDE_EN_ES_RU,
  "multitude_en":MULTITUDE_EN,
  "multitude_es":MULTITUDE_ES,
  "multitude_ru":MULTITUDE_RU
}[DATASET_NAME]
DATA=DATASET["data"]

#show number of record per split
print("Train Set:", len(DATA[DATA.split=="train"]))
print("Test Set:", len(DATA[DATA.split=="test"]))
# print("Dev Set:", len(DATA[DATA.split=="val"]))
print(DATA.class_multi.value_counts())
print(DATA.class_binary.value_counts())

#generate ids(rows ids) per split
ids=np.array(range(len(DATA)))
train_ids=ids[DATA.split=="train"]
test_ids=ids[DATA.split=="test"]
#  val_ids=ids[DATA.split=="val"]

# %% [markdown]
# # Model Definition

# %%

config=EmbBERTaConfig(
  element2class={c:i for i,c in enumerate(DATA[TASK].unique())},
  max_token_len=MAX_SEQ_LEN,
  pretrained_model=PRETRAINED_MODEL)
  
print("Configuration")
print(config)
model=EmbBERTa(config)
classid2class={v:k for k,v in model.config.element2class.items()}
print("Model layers")

#only loads the transformer weights
if LOAD_FROM_CHECKPOINT:
  loaded_checkpoint_model=EmbBERTa.from_pretrained(CHECKPOINT)
  model.transformer_module.load_state_dict(loaded_checkpoint_model.transformer_module.state_dict())

# %%
id2text=DATA["text"].to_dict()
id2tokens=DATA.text.progress_apply(lambda x: {k:torch.tensor(v) for k,v in model.tokenizer(x).items()})

#clip to seq len
id2tokens=id2tokens.map(lambda x :{k:v[:model.config.max_token_len]  for k,v in x.items()})
id2class=DATA[TASK].progress_apply(lambda x:  model.config.element2class[x]).to_dict()

# %% [markdown]
# # Dataset Definition
# %%
# Loss definition

train_dataset=TextDataset(train_ids,id2text,id2tokens,id2class)
test_dataset=TextDataset(test_ids,id2text,id2tokens,id2class)
# val_dataset=TextDataset(val_ids,id2text,id2tokens,id2class)

train_dataloader=DataLoader(train_dataset, shuffle=True,  num_workers=32,batch_size=BATCH_SIZE,collate_fn=collate_fn)
test_dataloader=DataLoader(test_dataset, shuffle=True, batch_size=BATCH_SIZE,collate_fn=collate_fn)
# val_dataloader=DataLoader(val_dataset, shuffle=True,  batch_size=BATCH_SIZE,collate_fn=collate_fn)

print("Train",len(train_dataloader))
print("Test",len(test_dataloader))
# print("Val",len(val_dataloader))

if N_STEPS is None:
  steps_per_epoch = len(train_dataloader)
  N_STEPS = steps_per_epoch * N_EPOCHS
  print(f"Steps per epoch: {steps_per_epoch}")
  print(f"Total steps for {N_EPOCHS} epoch(s): {N_STEPS}")

criterion = losses.TripletMarginLoss(distance = distances.CosineSimilarity(),margin=MARGIN,smooth_loss=SMOOTH_LOSS)
miner = miners.MultiSimilarityMiner()
model=model.to(device)
optimizer=torch.optim.AdamW(
      [
        {"params": model.parameters(), "lr": LR},
      ],
    eps = 1e-8
)
if USE_SCHEDULER:
  warmup_steps = int(0.1 * N_STEPS)
  scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=N_STEPS-warmup_steps
    )
steps=0

last_diff=-1
STATS={
    "train":[],
    # "val":[],
    "test":[]
    }

scaler = GradScaler()

# %% [markdown]
# # Training loop

# %%
stats=[]
encoded_loaders={}
best_model=""
try:
  pbar.close()
except: 
  pass
pbar=tqdm(total=N_STEPS)
epoch=0

optimizer.zero_grad()

while steps<N_STEPS:
  for batch_id,batch in enumerate(train_dataloader):
    input_for_model={k:v.to(device) for k,v in batch["data"].items()}
    element_class=batch["class"]
    
    with autocast():
      p_emb=model(input_for_model)
      if PAIR_MINING:
        hard_pairs = miner(p_emb, element_class)
        loss = criterion(p_emb, element_class, hard_pairs)
      else:
        loss= criterion(p_emb, element_class)
        
    scaler.scale(loss).backward()
    
    if ((batch_id + 1) % GRADIENT_ACCUMULATION_STEPS == 0) or (batch_id + 1 == len(train_dataloader)):
        scaler.step(optimizer)
        scaler.update()
        if USE_SCHEDULER:
            scheduler.step()
        optimizer.zero_grad()
    
    steps+=1

    w=stats[-50:]
    pbar.set_description(f'Epoch {steps/len(train_dataloader):.2f} Loss {sum(w)/len(w):.6f}')
    pbar.update()

    if (steps%PLOT_EVERY==0 and N_EPOCHS is None) or (steps/len(train_dataloader)==1 and N_EPOCHS is not None):
      with torch.no_grad():
        train_loader = encode(model, train_dataloader, device, max_batches=500)
        embedder = embed_umap(train_loader)
          
      torch.cuda.empty_cache()
      for dl_name,loader in zip(["train","test"],[train_dataloader,test_dataloader]):
        print(dl_name) 
        epoch=steps/len(train_dataloader)
        filename=f'{PATH_SAVE}/images/{dl_name}/{epoch}.png'
        if dl_name=="train":
          encoded_loader=train_loader
        else:
          encoded_loader=encode(model,loader,device)
        encoded_loaders[dl_name]=encoded_loader
        plot_umap_from_encoded_loader(encoded_loader,embedder,model.config.element2class,filename)
        
        pdist=pairwise_cosine_distance(encoded_loader,device)
        inter,intra=compute_inter_intra(pdist)
        diff=intra-inter
        

        print(f'Inter similarity: {inter:.4f}, Intra similarity: {intra:.4f} Diff: {diff:.4f}')
        STATS[dl_name].append({
          "epoch":epoch,
          "inter":inter,
          "intra":intra,
          "diff":diff,
        })
        if dl_name=="train" and diff>last_diff:
          last_diff=diff
          print("Saving the model! A new best model has been found.")
          model.save_pretrained(f'{PATH_MODEL}/epoch={epoch}')
          model.tokenizer.save_pretrained(f'{PATH_MODEL}/epoch={epoch}')
          best_model=f'{PATH_MODEL}/epoch={epoch}'
          
    if steps%UPDATE_MARGIN_EVERY==0:
      MARGIN+=DELTA_MARGIN 
      MARGIN=min(MAX_MARGIN,MARGIN)
      print(f"Margin updated to {MARGIN}")
      criterion = losses.TripletMarginLoss(distance = distances.CosineSimilarity(),margin=MARGIN,smooth_loss=SMOOTH_LOSS)

os.makedirs(f'{PATH_MODEL}/best', exist_ok=True)
os.system(f'cp -r {best_model}/* {PATH_MODEL}/best/')
print(f"Best model saved into {PATH_MODEL}/best")
  
import json
json.dump(STATS,open(PATH_STATS,"w"),indent=2)