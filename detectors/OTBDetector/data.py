import pandas as pd
import random
random.seed(42)

# Loading the Multitude dataset from the json files
print("Loading the Multitude dataset from the json files...")

MULTITUDE = pd.read_csv("multitude_v3_mAA.csv")

# Extracting splits
train_data = MULTITUDE[MULTITUDE["split"]=="train"].copy()
test_data = MULTITUDE[MULTITUDE["split"]=="test"].copy()

# Updating the splits
train_data["split"]="train"
test_data["split"]="test"

# Concatenating the splits
MULTITUDE = pd.concat([train_data, test_data]).reset_index(drop=True)

MULTITUDE["class_binary"]=MULTITUDE["multi_label"].apply(lambda x: "human" if x=="human" else "machine")
MULTITUDE["class_multi"]=MULTITUDE["multi_label"]

MULTITUDE=MULTITUDE[["text","class_binary","class_multi","split","language"]]

print("\nData split distribution:")
print(MULTITUDE['split'].value_counts())
print("\nClass distribution in each split:")
for split in ['train', 'test']:
    print(f"\n{split.upper()} split:")
    split_data = MULTITUDE[MULTITUDE['split'] == split]
    print(split_data['class_multi'].value_counts())

MULTITUDE={
  "data":MULTITUDE
}

# ----------------------------------- #

print("Loading the Multitude EN-ES-RU dataset from the json files...")

MULTITUDE_EN_ES_RU = pd.read_csv("MULTITUDE_en-es-ru.csv")
MULTITUDE_EN_ES_RU["split"]="train"
MULTITUDE_EN_ES_RU = pd.concat([MULTITUDE_EN_ES_RU, test_data]).reset_index(drop=True)

# Preparing labels
MULTITUDE_EN_ES_RU["class_binary"]=MULTITUDE_EN_ES_RU["multi_label"].apply(lambda x: "human" if x=="human" else "machine")
MULTITUDE_EN_ES_RU["class_multi"]=MULTITUDE_EN_ES_RU["multi_label"]

# Final data
MULTITUDE_EN_ES_RU=MULTITUDE_EN_ES_RU[["text","class_binary","class_multi","split","language"]]

print("\nEN-ES-RUData split distribution:")
print(MULTITUDE_EN_ES_RU['split'].value_counts())
print("\nClass distribution in each split:")
for split in ['train', 'test']:
    print(f"\n{split.upper()} split:")
    split_data = MULTITUDE_EN_ES_RU[MULTITUDE_EN_ES_RU['split'] == split]
    print(split_data['class_multi'].value_counts())

MULTITUDE_EN_ES_RU={
  "data":MULTITUDE_EN_ES_RU
}

# ----------------------------------- #

print("Loading the Multitude EN dataset from the json files...")

MULTITUDE_EN = pd.read_csv("MULTITUDE_en.csv")
MULTITUDE_EN["split"]="train"
MULTITUDE_EN = pd.concat([MULTITUDE_EN, test_data]).reset_index(drop=True)

# Preparing labels
MULTITUDE_EN["class_binary"]=MULTITUDE_EN["multi_label"].apply(lambda x: "human" if x=="human" else "machine")
MULTITUDE_EN["class_multi"]=MULTITUDE_EN["multi_label"]

# Final data
MULTITUDE_EN=MULTITUDE_EN[["text","class_binary","class_multi","split","language"]]

print("\nEN Data split distribution:")
print(MULTITUDE_EN['split'].value_counts())
print("\nClass distribution in each split:")
for split in ['train', 'test']:
    print(f"\n{split.upper()} split:")
    split_data = MULTITUDE_EN[MULTITUDE_EN['split'] == split]
    print(split_data['class_multi'].value_counts())

MULTITUDE_EN={
  "data":MULTITUDE_EN
}

# ----------------------------------- #

print("Loading the Multitude ES dataset from the json files...")

MULTITUDE_ES = pd.read_csv("MULTITUDE_es.csv")
MULTITUDE_ES["split"]="train"
MULTITUDE_ES = pd.concat([MULTITUDE_ES, test_data]).reset_index(drop=True)

# Preparing labels
MULTITUDE_ES["class_binary"]=MULTITUDE_ES["multi_label"].apply(lambda x: "human" if x=="human" else "machine")
MULTITUDE_ES["class_multi"]=MULTITUDE_ES["multi_label"]

# Final data
MULTITUDE_ES=MULTITUDE_ES[["text","class_binary","class_multi","split","language"]]

print("\nES Data split distribution:")
print(MULTITUDE_ES['split'].value_counts())
print("\nClass distribution in each split:")
for split in ['train', 'test']:
    print(f"\n{split.upper()} split:")
    split_data = MULTITUDE_ES[MULTITUDE_ES['split'] == split]
    print(split_data['class_multi'].value_counts())

MULTITUDE_ES={
  "data":MULTITUDE_ES
}

# ----------------------------------- #

print("Loading the Multitude RU dataset from the json files...")

MULTITUDE_RU = pd.read_csv("MULTITUDE_ru.csv")
MULTITUDE_RU["split"]="train"
MULTITUDE_RU = pd.concat([MULTITUDE_RU, test_data]).reset_index(drop=True)

# Preparing labels
MULTITUDE_RU["class_binary"]=MULTITUDE_RU["multi_label"].apply(lambda x: "human" if x=="human" else "machine")
MULTITUDE_RU["class_multi"]=MULTITUDE_RU["multi_label"]

# Final data
MULTITUDE_RU=MULTITUDE_RU[["text","class_binary","class_multi","split","language"]]

print("\nRU Data split distribution:")
print(MULTITUDE_RU['split'].value_counts())
print("\nClass distribution in each split:")
for split in ['train', 'test']:
    print(f"\n{split.upper()} split:")
    split_data = MULTITUDE_RU[MULTITUDE_RU['split'] == split]
    print(split_data['class_multi'].value_counts())

MULTITUDE_RU={
  "data":MULTITUDE_RU
}