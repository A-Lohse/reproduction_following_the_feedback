#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd 
import numpy as np
from pathlib import Path
from tqdm.auto import tqdm
import ast
import json
import os

from ppfb import ProjectPaths

import datasets
from datasets import Dataset
from datasets import load_metric

from sklearn.preprocessing import MultiLabelBinarizer


# In[2]:


pp = ProjectPaths()
DATA_PATH = pp.DATA.PREPROCESSED 
MODEL_PATH = pp.RESULTS.MODELS


# In[3]:


labelled_posts = pd.read_csv(DATA_PATH / "handlabelled topics.csv", index_col = 0)


# In[4]:


train = labelled_posts[:6000].copy() #the first 6000 are the training set
test = labelled_posts[6000:].copy()


# In[5]:


test['label_daniel'] = test['label_daniel'].astype(str)
test['label_frederik'] = test['label_frederik'].astype(str)
test['label_august'] = test['label_august'].astype(str)


# In[6]:


d_labs = []
f_labs = []
a_labs = []

labels = []
not_equal_idx = []
all_equal = []

for idx in test.index:
    d = [int(lab) for lab in test.loc[idx,'label_daniel'].split(",")]
    d.sort()
    
    f = [int(lab) for lab in test.loc[idx,'label_frederik'].split(",")]
    f.sort()
    
    a = [int(lab) for lab in test.loc[idx,'label_august'].split(",")]
    a.sort()
    
    d_labs.append(d)
    f_labs.append(f)
    a_labs.append(a)

    
    #equal1 = d == f
    #equal2 = d == a #if all have to be equal we only have to check 2  
    
    #equal = equal1 and equal2
    
    if (d == f) or (d == a): #if any two are of the labels are equal 
        labels.append(d) #could be eather d or a as they are the same
    elif (f==a):
        labels.append(f)
    else:
        not_equal_idx.append(idx)

    #how many do they all agree on 
    if (d == f) and (d == a) and (f==a):
        all_equal.append(idx)


# In[7]:


#len(equal_idx)


# In[8]:
test = test[~test.index.isin(not_equal_idx)] #remove obs wher not two of the three labellers agree



test['label'] = labels #pd.Series(d_labs).values #does not matter which one (of d_labs, f_labs or a_labs) as i only take inersection

#test = test[equal_idx]

# In[9]:
###### Print some numbers for paper

print("Number of test posts where no one agreed:",len(not_equal_idx))
print("Number of test posts where at least two agreed:",len(labels))
print("Number of test posts where all three agreed on all:",len(all_equal))



mlb = MultiLabelBinarizer()

test_labs = pd.DataFrame(mlb.fit_transform(test['label']),columns=mlb.classes_, index=test.index)


# In[10]:


test_labs.sum()


# ### Clean up training labels (the na's are the observattions that should not be coded) 

# In[11]:


a_idx = train.loc[~train['label_august'].isna(),'label_august'].index
d_idx = train.loc[~train['label_daniel'].isna(),'label_daniel'].index
f_idx = train.loc[~train['label_frederik'].isna(),'label_frederik'].index


# In[12]:


train.loc[a_idx,'label'] = train.loc[~train['label_august'].isna(),'label_august']
train.loc[d_idx,'label'] = train.loc[~train['label_daniel'].isna(),'label_daniel']
train.loc[f_idx,'label'] = train.loc[~train['label_frederik'].isna(),'label_frederik']


# In[13]:


int_labs = []

for i, labs in enumerate(train['label'].astype(str)):
    labs = labs.split(",")
    
    int_labs_small = []
    for lab in labs:
        int_labs_small.append(int(lab))
    
    int_labs.append(int_labs_small)


# In[14]:


train['label'] = int_labs


# #### Split trainset  into validation and train 

# In[15]:


val_idx = train.sample(frac = 0.2,random_state= 0).index


# In[16]:


validation = train.loc[val_idx]
train = train.drop(val_idx)


# In[17]:


mlb = MultiLabelBinarizer()

train_labs = pd.DataFrame(mlb.fit_transform(train['label']),columns=mlb.classes_, index=train.index)
val_labs = pd.DataFrame(mlb.fit_transform(validation['label']),columns=mlb.classes_, index=validation.index)


# In[18]:


#print("Train label share:\n",train_labs.sum(axis = 0) / len(train_labs),
#      "\n\nValidation label share:\n",val_labs.sum(axis = 0) / len(val_labs))


# ### Create transformers Dataset class for all 3 datasets

# In[19]:


train_dataset = Dataset.from_dict({"text": train['message'].values,
                                 'labels' : train_labs.astype(int).values.tolist()})
val_dataset = Dataset.from_dict({"text": validation['message'].values,
                                 'labels' : val_labs.astype(int).values.tolist()})
test_dataset = Dataset.from_dict({"text": test['message'].values,
                                 'labels' : test_labs.astype(int).values.tolist()})

# In[20]:


all_dataset = datasets.DatasetDict({'train':train_dataset,
                                    'validation': val_dataset,
                                    'test':test_dataset})

SAVE = False
if SAVE:
    all_dataset.save_to_disk(DATA_PATH / "predict_topic_dataset_split")
    print("all done - saved data")

else:
    print("all done - did not save data, change argument SAVE to True")
