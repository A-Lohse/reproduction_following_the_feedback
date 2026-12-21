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
from torch.nn.functional import normalize

from torch.optim import AdamW
from torch.nn import BCEWithLogitsLoss 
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
#logging.getLogger().setLevel(logging.INFO)


pp = ProjectPaths()
DATA_PATH = pp.DATA.PREPROCESSED 
MODEL_PATH = pp.RESULTS.MODELS




def tokenize_function(examples,tokenizer_func):
    return tokenizer_func(examples["text"], padding='max_length', truncation=True, max_length = 512) #padding = "max_length" before



def compute_metrics(eval_pred):
    logits, labels = eval_pred
    
  
    #get predictions by taking the sigmoid on the logits
    sigmoid = torch.nn.Sigmoid()
    probs = sigmoid(torch.Tensor(logits))
    # next, use threshold to turn them into integer predictions
    predictions = np.zeros(probs.shape)
    predictions[np.where(probs >= 0.5)] = 1
          
    met_dict = {}
    
    met_dict['Recall'] = recall_score(y_pred = predictions, y_true = labels, average = "macro")
    met_dict['Precision'] = precision_score(y_pred = predictions, y_true = labels, average = "macro")
    met_dict['F1'] =  f1_score(y_pred = predictions, y_true = labels, average = "macro")
    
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


# remember to change to "cuda" instead of specified "cuda:2" when available
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    
all_dataset = datasets.load_from_disk(DATA_PATH / "predict_topic_dataset_split")

classes = list(range(np.array(all_dataset['train']['labels']).shape[1]))

#calculate weghts on the full dataset
s1 = np.array(all_dataset['train']['labels']).sum(axis =0)
s2 = np.array(all_dataset['validation']['labels']).sum(axis =0)
s3 = np.array(all_dataset['test']['labels']).sum(axis =0)

class_counts = s1 +s2 + s3
n_labels = sum(class_counts)
weigths = 1 / torch.tensor(class_counts / n_labels).to(device) #because multilabel i divice by the total label count and not the post count
 
weigths = normalize(weigths, p=1.0, dim = 0) #p is the sum
#print(weigths)      
#print(weigths.sum())                   

# In[73]:



# ### Read in model and tokenizer

# ### Tokenize datasets

# In[74]:


# #### Define models to use

# models: https://scandeval.github.io/nlu-benchmark/

# In[78]:


ft_botxo = str(MODEL_PATH / "finetuned_botxo_model")
ft_dfm = str(MODEL_PATH / "finetuned_dfm-encoder-larger-v1")
ft_nb = str(MODEL_PATH / "finetuned_nb-bert-large")
ft_scandi = str(MODEL_PATH / "finetuned_ScandiBERT")


models_list = [#ft_botxo, #remove from hugging face for some reason
               #'Maltehb/danish-bert-botxo', #remove from hugging face for some reason
               ft_dfm, #trained
               "chcaa/dfm-encoder-large-v1",#trained
               ft_nb,
               "NbAiLab/nb-bert-large",
               ft_scandi,
               "vesteinn/ScandiBERT",
               "bert-base-multilingual-cased"
]

tokenizer_list = [#'Maltehb/danish-bert-botxo', #remove from hugging face for some reason
                  #'Maltehb/danish-bert-botxo', #remove from hugging face for some reason
                  "chcaa/dfm-encoder-large-v1",#trained
                  "chcaa/dfm-encoder-large-v1",#trained
                  "NbAiLab/nb-bert-large",
                  "NbAiLab/nb-bert-large",
                  "vesteinn/ScandiBERT",
                  "vesteinn/ScandiBERT",
                  "bert-base-multilingual-cased"
]

# # Train and save models
#print(device)
#print(torch.cuda.device_count())


TRAIN = True

if TRAIN:
    
    
    #initiate training arguments
    training_args = TrainingArguments(output_dir="test_trainer",
                                      overwrite_output_dir = True, 
                                      learning_rate=5e-05, #changed from 3e-05
                                      weight_decay= 0.01,
                                      per_device_train_batch_size = 8,#changed from 32
                                      per_device_eval_batch_size=8,
                                      num_train_epochs=10, #changed from 3
                                      evaluation_strategy="steps", #steps,
                                      save_strategy = "steps", #steps,
                                      save_steps = 10, #changed from 10
                                      load_best_model_at_end=True,
                                      logging_steps = 1,
                                      eval_steps=10) #changed from 10
    print("About to train model(s) with {} epochs, lr {} and eval_step {}".format(training_args.num_train_epochs, training_args.learning_rate, training_args.eval_steps))
    
    folder_path = input("What (new) foldername should all the models be saved in?")
    
    folder_path = Path(MODEL_PATH / folder_path)
    
    if not folder_path.is_dir():
            os.mkdir(folder_path)
        
    
    for i, m in enumerate(models_list):
        
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_list[i],model_max_length = 512) 
        tokenized_datasets = all_dataset.map(tokenize_function, fn_kwargs= {"tokenizer_func": tokenizer})
        tokenized_datasets.set_format('torch')
                 
        m_name = m.split("/")[-1] + ".pt"
        m_path = Path(folder_path / m_name)
        #m_path = Path(folder_path / m.split("/")[-1]) #not a directory but the model name
        
        #if not m_path.is_dir():
            #os.mkdir(m_path)
        

        #m_name = "topic_{}_model.pt".format()


        #m_path = Path(MODEL_PATH / "topic_prediction_models" / m.split("/")[-1])

        train_set = Dataset.from_dict({"label": tokenized_datasets['train']['labels'],
                                       "input_ids": tokenized_datasets['train']['input_ids'],
                                       "attention_mask": tokenized_datasets['train']['attention_mask']})
          
        val_set = Dataset.from_dict({"label": tokenized_datasets['validation']['labels'],
                                           "input_ids": tokenized_datasets['validation']['input_ids'],
                                            "attention_mask": tokenized_datasets['validation']['attention_mask']})                                   
        
        try:
            model = AutoModelForSequenceClassification.from_pretrained(m, 
                                                                       num_labels = 16,
                                                                       max_length = 512,
                                                                      problem_type="multi_label_classification")
        except:
            model = AutoModelForSequenceClassification.from_pretrained(m, 
                                                                       num_labels = 16,
                                                                       max_length = 512, 
                                                                       from_flax = True,
                                                                      problem_type="multi_label_classification")
            print("loading from flax")
        
        model.train()


        #freeze the paremeters
        #for param in model.base_model.parameters():
         #   param.requires_grad = False

        model.to(device)


        #print(weigths.shape)

        #add lr rate decay
        #collaps label 14 with 5 and 4
        #collaps label 3 with 8 and 1

        #define Trainer
        trainer = MyTrainer(
                model=model,
                args=training_args,
                train_dataset= train_set,
                eval_dataset= val_set,
                compute_metrics=compute_metrics,
                class_weigths = weigths)

        #train
        trainer.train() #actually train the model


        #save model
        model.to(torch.device('cpu')) #send to cpu and save
        torch.save(model, m_path)

        #clear up some memory
        torch.cuda.empty_cache()
        del model, trainer, train_set, val_set


