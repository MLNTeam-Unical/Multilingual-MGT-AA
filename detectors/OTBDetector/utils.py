from torch.utils.data import Dataset,DataLoader
import torch
import numpy as np
import umap
import matplotlib.pyplot as plt
import pandas as pd
import torch.nn.functional as F



class TextDataset(Dataset):
  def __init__(self,ids,id2text,id2tokens,id2class,augment_fn=None):
    self.ids=ids
    self.id2text=id2text
    self.id2tokens=id2tokens
    self.id2class=id2class
    self.augment_fn=augment_fn
  def __getitem__(self,index):
      
      data=self.id2tokens[self.ids[index]]
      if self.augment_fn:
        data=self.augment_fn(data)
      r= {
          "text":self.id2text[self.ids[index]],
          "data": data,
          "class":self.id2class[self.ids[index]],
          }
      return r
  def __len__(self,):
      return len(self.ids)


def collate_fn(batch):
  max_tokens=max([b["data"]["input_ids"].shape[0] for b in batch])
  collated_batch={
      "text":[b["text"] for b in batch],
      "data":{k:torch.stack([torch.cat([b["data"][k],torch.zeros(max_tokens-b["data"][k].shape[0])]) for b in batch]).long() for k in  list(batch[0]["data"].keys())    },
      "class":torch.tensor([b["class"] for b in batch]).long(),
  }

  return collated_batch



@torch.no_grad()
def encode(model,loader,device,max_batches=None):
  CLASS=[]
  P_EMB=[]
  model.eval()
  
  for batch_id,batch in enumerate(loader):
      input_for_model={k:v.to(device) for k,v in batch["data"].items()}
      class_element=batch["class"].to(device)
      p_emb=model(input_for_model)
      CLASS.extend(class_element.cpu().numpy())
      P_EMB.extend(p_emb.cpu().numpy())
      if max_batches:
        if batch_id>max_batches:
          break
  model.train()
  return {
     "class":np.stack(CLASS),
     "p_emb":np.stack(P_EMB),
  }
@torch.no_grad()
def pairwise_cosine_distance(encoded,device,distance_fn=lambda x1,x2:F.cosine_similarity(x1.unsqueeze(0), x2.unsqueeze(1), dim=2)):
  class_element=torch.tensor(encoded["class"])
  p_emb=torch.tensor(encoded["p_emb"])
  unique=class_element.unique()
  PAIRWISE_DISTANCES={}
  for c1 in unique:
    PAIRWISE_DISTANCES[c1.item()]={}
    for c2 in unique:
      p1_embs=p_emb[class_element==c1]
      p2_embs=p_emb[class_element==c2]
      rnd_idx1=torch.arange(p1_embs.shape[0])[torch.rand((p1_embs.shape[0]))<0.3][:100]
      rnd_idx2=torch.arange(p2_embs.shape[0])[torch.rand((p2_embs.shape[0]))<0.3][:100]
      p1_embs=p1_embs[rnd_idx1].to(device)
      p2_embs=p2_embs[rnd_idx2].to(device)
      PAIRWISE_DISTANCES[c1.item()][c2.item()]=distance_fn(p1_embs,p2_embs).cpu().mean().item()
  return pd.DataFrame(PAIRWISE_DISTANCES)

def compute_inter_intra(pdist):
  inter=pdist.values[(1-np.eye(*pdist.shape)).astype(bool)].mean()
  intra=pdist.values[(np.eye(*pdist.shape)).astype(bool)].mean()
  return inter,intra

def embed_umap(encoded_loader):
  embedder=umap.UMAP()

  embedder.fit(X=encoded_loader["p_emb"])

  return embedder

def plot_umap_from_encoded_loader(encoded_loader,embedder,element2class,filename=None):
  embeddings=embedder.transform(encoded_loader["p_emb"])
  plt.figure(figsize=(8, 6))
  for class_name,class_id in element2class.items():
    plt.scatter(embeddings[encoded_loader["class"]==class_id][:, 0], embeddings[encoded_loader["class"]==class_id][:, 1],s=0.4, label=class_name)  # Replace color_labels with your actual labels or colors
  plt.title("UMAP Visualization")
  plt.legend()
  if filename:
    plt.savefig(filename)
  plt.close("all")

def plot_stats(stats):
  fig,axs=plt.subplots(len(stats),1,figsize=(12,8),sharex=True)
  for i,(split,split_data) in enumerate(stats.items()):
    data=pd.DataFrame().from_records(split_data)
    axs[i].set_title(split)
    for column in ["inter","intra","diff"]:
      data[column].plot(ax=axs[i],label=column)
  plt.legend()
  plt.show()


from sklearn.metrics import classification_report
@torch.no_grad()
def classify_by_distance(centroids,encoded_loader):
  encoded=torch.tensor(encoded_loader["p_emb"])
  
  sims=F.cosine_similarity(centroids.unsqueeze(1),encoded, dim=2)
  pred_class=sims.argmax(axis=0)
  target_class=encoded_loader["class"]
  return {
    "y_true":target_class,
    "y_pred":pred_class.cpu().numpy(),
    "logits":sims.cpu().numpy()
  }

def compute_centroids(encoded_loader,model):
  centroids=torch.cat([
  torch.tensor(encoded_loader["p_emb"][encoded_loader["class"]==c]).mean(dim=0).unsqueeze(0) for c in range(len(list(model.config.element2class)))
])
  return centroids
