DATAPATH = "./dataset/" #path to the folder containing dataset and extracted statistical features

from tqdm import tqdm
import glob
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, auc, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import GridSearchCV

multitude3mAA = pd.read_csv(f"{DATAPATH}multitude_v3_mAA.csv.gz")

files = glob.glob(f"multitude_v3_mAA.csv_*.csv.gz")
for f in tqdm(files, total= len(files)):
   detector = f.split('multitude_v3_mAA.csv_')[-1].replace('.csv.gz', '')
   df = pd.read_csv(f)
   if 'monoculars' in detector.lower():
      if 'gpt-j' in detector.lower(): continue
      multitude3mAA['monoculars'] = [float(str(x).replace('[','').replace(']','')) for x in df['monoculars']]
      multitude3mAA['ppl'] = [float(str(x).replace('[','').replace(']','')) for x in df['ppl']]
      multitude3mAA['x_ppl'] = [float(str(x).replace('[','').replace(']','')) for x in df['x_ppl']]
      multitude3mAA['bino'] = [float(str(x).replace('[','').replace(']','')) for x in df['binoculars']]
      multitude3mAA['fastdetectgpt'] = [float(str(x).replace('[','').replace(']','')) for x in df['fastgptdetect']]
      multitude3mAA['llmd1'] = [float(str(x).replace('[','').replace(']','')) for x in df['llmd1']]
   elif 'binoculars' in detector.lower():
      multitude3mAA['binoculars'] = [float(str(x).replace('[','').replace(']','')) for x in df['prediction_probs']]
   elif 's5' in detector.lower():
      multitude3mAA['ll'] = [float(str(x).replace('[','').replace(']','')) for x in df['ll']]
      multitude3mAA['entropy'] = [float(str(x).replace('[','').replace(']','')) for x in df['entropy']]
      multitude3mAA['rank'] = [float(str(x).replace('[','').replace(']','')) for x in df['rank']]
      multitude3mAA['log-rank'] = [float(str(x).replace('[','').replace(']','')) for x in df['log-rank']]
      multitude3mAA['llm-deviation'] = [float(str(x).replace('[','').replace(']','')) for x in df['llm_deviation']]
      multitude3mAA['llr'] = multitude3mAA['ll'].div(multitude3mAA['log-rank']).replace([np.inf, -np.inf], np.nan).fillna(0)
   elif 'tfidf-svm' in detector.lower():
      multitude3mAA['TF-IDF-SVM'] = df['TF-IDF-SVM']
   else:
      pass

id2label = dict(enumerate(multitude3mAA.multi_label.unique()))
label2id = {v: k for k, v in id2label.items()}

multitude3mAA['label'] = [label2id[x] for x in multitude3mAA['multi_label']]

param_grid = {
    'hidden_layer_sizes': [(10,),(100,),(1000,)],
    'activation': ['tanh', 'relu'],
    'solver': ['sgd', 'adam'],
    'alpha': [0.0001, 0.001, 0.01],
    'learning_rate': ['constant','adaptive'],
    'max_iter': [100, 1000],
}
metric = ["bino", "fastdetectgpt", "ppl", "rank", "log-rank", "ll", "entropy", "llm-deviation", "llr"]
train = multitude3mAA[multitude3mAA.split == "train"].reset_index(drop=True)
x_train = np.array(train[metric])#.reshape(-1, 1)
y_train = np.array(train['label'])#.reshape(-1, 1)
scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
test = multitude3mAA
x_test = np.array(test[metric])#.reshape(-1, 1)
y_test = np.array(test['label'])#.reshape(-1, 1)
x_test = scaler.transform(x_test)

clf = MLPClassifier(random_state=42)
find_clf = GridSearchCV(clf, param_grid = param_grid, cv = 5, verbose=2, n_jobs=-1)
clf = find_clf.fit(x_train, y_train)

print('*'*100)
print(clf.best_estimator_)

y_test_pred = clf.predict(x_test)
y_test_pred_prob = clf.predict_proba(x_test)
multitude3mAA[f's9-MLP-tuned'] = y_test_pred
multitude3mAA.to_csv('multitude_v3_mAA.csv_StatisticalEnsemble-MLP.csv.gz')

temp = multitude3mAA[multitude3mAA.split == "test"].reset_index(drop=True)
print(classification_report(temp['label'], temp[f's9-MLP-tuned'], digits=4))   