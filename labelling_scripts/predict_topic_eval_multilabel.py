import pandas as pd 
import numpy as np
from pathlib import Path
from tqdm.auto import tqdm
import ast
import json
import os

from ppfb import ProjectPaths

import torch
import torch.nn as nn
from torch.utils.data import DataLoader 
from torch.optim import AdamW
from torch.nn import BCEWithLogitsLoss 
from torch.nn.functional import normalize

import evaluate

import transformers
from transformers import AutoTokenizer
from transformers import TrainingArguments
from transformers import Trainer
from transformers import get_scheduler
from transformers import AutoModelForSequenceClassification
from transformers import AutoModel
import jax

import datasets
from datasets import Dataset
from datasets import load_metric

from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import recall_score, precision_score, f1_score

import logging
logging.getLogger().setLevel(logging.INFO)

pp = ProjectPaths()
DATA_PATH = pp.DATA.PREPROCESSED 
MODEL_PATH = pp.RESULTS.MODELS

def tokenize_function(examples,tokenizer_func):
    return tokenizer_func(examples["text"], padding="max_length", truncation=True, max_length = 512)

# ### Create metric function

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    
  
    #get predictions by taking the sigmoid on the logits
    sigmoid = torch.nn.Sigmoid()
    probs = sigmoid(torch.Tensor(logits))
    # next, use threshold to turn them into integer predictions
    predictions = np.zeros(probs.shape)
    predictions[np.where(probs >= 0.5)] = 1
          
    met_dict = {}
    
    met_dict['Recall'] = list(recall_score(y_pred = predictions, y_true = labels, average = None))
    met_dict['Precision'] = list(precision_score(y_pred = predictions, y_true = labels, average = None))
    met_dict['F1'] =  list(f1_score(y_pred = predictions, y_true = labels, average = None))
    
    
    met_dict['Recall_m'] = recall_score(y_pred = predictions, y_true = labels, average = "macro")
    met_dict['Precision_m'] = precision_score(y_pred = predictions, y_true = labels, average = "macro")
    met_dict['F1_m'] =  f1_score(y_pred = predictions, y_true = labels, average = "macro")
    
    met_dict['Recall_w'] = recall_score(y_pred = predictions, y_true = labels, average = 'weighted')
    met_dict['Precision_w'] = precision_score(y_pred = predictions, y_true = labels, average = 'weighted')
    met_dict['F1_w'] =  f1_score(y_pred = predictions, y_true = labels, average = 'weighted')
    
    
    met_dict['Recall_samples'] = recall_score(y_pred = predictions, y_true = labels, average = 'samples')
    met_dict['Precision_samples'] = precision_score(y_pred = predictions, y_true = labels, average = 'samples')
    met_dict['F1_samples'] =  f1_score(y_pred = predictions, y_true = labels, average = 'samples')
    
    return met_dict


class MyTrainer(Trainer):
    def __init__(self, class_weigths, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cw = class_weigths
        
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.get("labels")
        # forward pass
        outputs = model(**inputs)
        logits = outputs.get('logits')
        # compute multilabel loss
        loss_fct = torch.nn.BCEWithLogitsLoss(weight=self.cw)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), 
                        labels.float().view(-1, self.model.config.num_labels))
        
        return (loss, outputs) if return_outputs else loss

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

#read in data
all_dataset = datasets.load_from_disk(DATA_PATH / "predict_topic_dataset_split")

classes = list(range(np.array(all_dataset['train']['labels']).shape[1]))

#calculate weghts on the full dataset
s1 = np.array(all_dataset['train']['labels']).sum(axis =0)
s2 = np.array(all_dataset['validation']['labels']).sum(axis =0)
s3 = np.array(all_dataset['test']['labels']).sum(axis =0)

class_counts = s1 +s2 + s3
n_labels = sum(class_counts)
weigths = 1 / torch.tensor(class_counts / n_labels).to(device) #because multilabel i divide by the total label count and not the post count
 
weigths = normalize(weigths, p=1.0, dim = 0) #p is the sum




# ### Read in model and tokenizer
ft_botxo = str(MODEL_PATH / "finetuned_botxo_model")
ft_dfm = str(MODEL_PATH / "finetuned_dfm-encoder-larger-v1")
ft_nb = str(MODEL_PATH / "finetuned_nb-bert-large")
ft_scandi = str(MODEL_PATH / "finetuned_ScandiBERT")

models_list = [ft_botxo, #remove from hugging face for some reason
               'Maltehb/danish-bert-botxo', #remove from hugging face for some reason
               ft_dfm,
               "chcaa/dfm-encoder-large-v1",
               ft_nb,
               "NbAiLab/nb-bert-large",
               ft_scandi,
               "vesteinn/ScandiBERT",
               "bert-base-multilingual-cased"
              ]

tokenizer_list = ['Maltehb/danish-bert-botxo', #remove from hugging face for some reason
                  'Maltehb/danish-bert-botxo', #remove from hugging face for some reason
                  "chcaa/dfm-encoder-large-v1",
                  "chcaa/dfm-encoder-large-v1",
                  "NbAiLab/nb-bert-large",
                  "NbAiLab/nb-bert-large",
                  "vesteinn/ScandiBERT",
                  "vesteinn/ScandiBERT",
                  "bert-base-multilingual-cased"
                 ]

EVALUATE = True

if EVALUATE:
    
    eval_path = str(input("which folder of models do you want to evaluate?"))
    
    model_val_metrics = {}
    model_test_metrics = {}
    
    for i, m in enumerate(models_list):
        
        key = m.split("/")[-1]


        print("Working on model", key)
        
        
        
        model_val_metrics[key] = {}
        model_test_metrics[key] = {}
        
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_list[i])
        tokenized_datasets = all_dataset.map(tokenize_function, fn_kwargs= {"tokenizer_func": tokenizer})
        tokenized_datasets.set_format('torch')
            
            
        m_name = key + ".pt"

        m_path = Path(MODEL_PATH / eval_path / m_name)

        model = torch.load(m_path)
        model.eval() #set to evaluate
        model.to(device)

        val_set = Dataset.from_dict({"label": tokenized_datasets['validation']['labels'],
                                 "input_ids": tokenized_datasets['validation']['input_ids'],
                                 "attention_mask": tokenized_datasets['validation']['attention_mask']})  

        test_set = Dataset.from_dict({"label": tokenized_datasets['test']['labels'],
                     "input_ids": tokenized_datasets['test']['input_ids'],
                     "attention_mask": tokenized_datasets['test']['attention_mask']})  


        training_args = TrainingArguments(output_dir="test_trainer",
                                              do_train= False,
                                              do_predict= True,
                                              per_device_eval_batch_size=8,
                                              dataloader_drop_last = False )

        #define Trainer
        trainer = MyTrainer(model = model,
                        args= training_args,
                        compute_metrics = compute_metrics,
                         class_weigths = weigths) #not really used in eval, but good to have 

        val_results = trainer.predict(val_set)
        test_results = trainer.predict(test_set)

        model_val_metrics[key] = val_results.metrics
        model_test_metrics[key] = test_results.metrics
    
     
    #save metrics    
    with open(MODEL_PATH / eval_path / "val_metrics.txt","w") as handle:
        json.dump(model_val_metrics, handle)
        
    with open(MODEL_PATH / eval_path / "test_metrics.txt","w") as handle:
        json.dump(model_test_metrics, handle)
    
    
print("-------------------------------------VALIDATION METRICS----------------------------")

print(pd.DataFrame(model_val_metrics).T)
      
print("-------------------------------------TEST METRICS----------------------------")

print(pd.DataFrame(model_test_metrics).T)
         
print("-------------------------------------DONE CALCULATING EVAL METRICS----------------------------")


