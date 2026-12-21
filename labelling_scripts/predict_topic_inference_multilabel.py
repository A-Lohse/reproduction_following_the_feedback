import pandas as pd 
import numpy as np
from pathlib import Path
from tqdm.auto import tqdm
import ast
import json
import os
from os import listdir
from os.path import isfile, join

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
EXPORT_PATH = pp.BASE / "pipeline"/ "export"


def tokenize_function(examples,tokenizer_func):
    return tokenizer_func(examples["text"], padding="max_length", truncation=True, max_length = 512)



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

#set up device 
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")






#calculate weigths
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



#read in data
#mp_posts = pd.read_csv(DATA_PATH / "final_clean.csv", index_col = 0)
mp_posts = pd.read_parquet(EXPORT_PATH / "posts.parquet")

inference_dataset = Dataset.from_dict({"text": mp_posts['message'].values})


##### Inference
inference_folder = input("What folder du you want your model from?")

onlyfiles = [f for f in listdir(Path(MODEL_PATH / inference_folder)) if isfile(join(Path(MODEL_PATH / inference_folder), f))]
print("Files in directory: {}".format(onlyfiles))

inference_model = input("What model do you want from the folder?")

#inference_model = 'Maltehb/danish-bert-botxo' #choose best model



m_path = Path(MODEL_PATH / inference_folder / inference_model)

model = torch.load(m_path)
model.eval()
model.to(device)


tokenizer_name = input("What tokenizer should be used (name of base model on huggingface")

tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

tokenized_inference_dataset = inference_dataset.map(tokenize_function, fn_kwargs= {"tokenizer_func": tokenizer})
tokenized_inference_dataset.set_format('torch')



print("Model and tokenizer loaded - preceeding to do inference")

topic_dict = {"index": list(mp_posts.index),
              "id": list(mp_posts['id'].values)}

training_args = TrainingArguments(output_dir="test_trainer",
                                          do_train= False,
                                          do_predict= True,
                                          per_device_eval_batch_size=8,
                                          dataloader_drop_last = False)
    #define Trainer
trainer = MyTrainer(model =model,
                    args = training_args,
                     class_weigths = weigths) #not really used in inference, but good to have 


inference_results = trainer.predict(tokenized_inference_dataset) #logits for each class 
        
topic_dict['logits'] = inference_results.predictions
logits = inference_results.predictions

# get preicted clasees from sigmoid 
sigmoid = torch.nn.Sigmoid()
probs = sigmoid(torch.Tensor(logits))
# next, use threshold to turn them into integer predictions
predictions = np.zeros(probs.shape)
predictions[np.where(probs >= 0.5)] = 1

topic_dict['preds'] = predictions     


#save all the metrics
logits_df = pd.DataFrame(logits)
logits_df['id'] = topic_dict['id']
logits_df.to_csv(DATA_PATH / "topic_prediciton_logits.csv")

probs_df = pd.DataFrame(probs, index = topic_dict['index'])
probs_df['id'] = topic_dict['id']
probs_df.to_csv(DATA_PATH / "topic_prediciton_probs.csv")


prediction_df = pd.DataFrame(predictions)
prediction_df['id'] = topic_dict['id']
prediction_df.to_csv(DATA_PATH / "topic_prediciton.csv")

print("------------------INFERENCE DONE---------------------")