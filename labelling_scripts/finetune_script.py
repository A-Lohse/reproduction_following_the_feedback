#!/usr/bin/env python
# coding: utf-8

# # Finetuning a pretrained BERT
# 
# Model: https://huggingface.co/Maltehb/danish-bert-botxo?text=K%C3%B8benhavn+er+%5BMASK%5D+i+Danmark
# 
# Finetuning guide: https://huggingface.co/course/chapter7/3?fw=pt#fine-tuning-distilbert-with-the-trainer-api

# In[97]:


from transformers import AutoTokenizer, AutoModelForPreTraining, AutoModelForMaskedLM
from transformers import TrainingArguments, Trainer
from datasets import Dataset
import numpy as np
import evaluate
import pandas as pd
import torch

from ppfb import ProjectPaths
import collections
import numpy as np

from transformers import default_data_collator
from transformers import DataCollatorForLanguageModeling
from transformers import TrainingArguments
from transformers import Trainer



# In[98]:


def tokenize_function(examples):
    result = tokenizer(examples["text"], truncation=True)
    if tokenizer.is_fast:
        result["word_ids"] = [result.word_ids(i) for i in range(len(result["input_ids"]))]
    return result

def group_texts(examples):
    # Concatenate all texts
    concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
    # Compute length of concatenated texts
    total_length = len(concatenated_examples[list(examples.keys())[0]])
    # We drop the last chunk if it's smaller than chunk_size
    total_length = (total_length // CHUNK_SIZE) * CHUNK_SIZE
    # Split by chunks of max_len
    result = {
        k: [t[i : i + CHUNK_SIZE] for i in range(0, total_length, CHUNK_SIZE)]
        for k, t in concatenated_examples.items()
    }
    # Create a new labels column
    result["labels"] = result["input_ids"].copy()
    return result

def whole_word_masking_data_collator(features):
    for feature in features:
        word_ids = feature.pop("word_ids")

        # Create a map between words and corresponding token indices
        mapping = collections.defaultdict(list)
        current_word_index = -1
        current_word = None
        for idx, word_id in enumerate(word_ids):
            if word_id is not None:
                if word_id != current_word:
                    current_word = word_id
                    current_word_index += 1
                mapping[current_word_index].append(idx)

        # Randomly mask words
        mask = np.random.binomial(1, wwm_probability, (len(mapping),))
        input_ids = feature["input_ids"]
        labels = feature["labels"]
        new_labels = [-100] * len(labels)
        for word_id in np.where(mask)[0]:
            word_id = word_id.item()
            for idx in mapping[word_id]:
                new_labels[idx] = labels[idx]
                input_ids[idx] = tokenizer.mask_token_id
        feature["labels"] = new_labels

    return default_data_collator(features)


#set parameters
with_comments = True
CHUNK_SIZE=128
wwm_probability = 0.2
BATCH_SIZE = 64
EPOCHS = 10

#load data
pol_posts = pd.read_csv("final_clean.csv")

if with_comments:
    pol_comments = pd.read_csv("politician_comments.csv")

    docs = pol_posts.message.to_list() + pol_comments.message.to_list()
else:
    docs = pol_posts.message.to_list()

docs = [doc for doc in docs if not pd.isna(doc)]



dataset = Dataset.from_dict({"text":docs})

tokenized_datasets = dataset.train_test_split(test_size=0.1)


# ## Load pretrained models


# model_checkpoint = "Maltehb/danish-bert-botxo"

for model_checkpoint in ["chcaa/dfm-encoder-large-v1",
                         "NbAiLab/nb-bert-large",
                         "vesteinn/ScandiBERT"]:

    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    model = AutoModelForMaskedLM.from_pretrained(model_checkpoint)

    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

    lm_datasets = tokenized_datasets.map(group_texts, batched=True)


    train_size = int(0.9 * lm_datasets.num_rows)
    test_size = int(0.1 * lm_datasets.num_rows)


    downsampled_dataset = lm_datasets.train_test_split(train_size=train_size, test_size=test_size, seed=42)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=0.15)



    # Show the training loss with every epoch
    logging_steps = len(downsampled_dataset["train"]) // BATCH_SIZE
    model_name = model_checkpoint.split("/")[-1]

    training_args = TrainingArguments(
        output_dir=f"{model_name}_finetuned_checkpoints",
        overwrite_output_dir=True,
        evaluation_strategy="epoch",
        save_strategy = "epoch",
        learning_rate=2e-5,
        weight_decay=0.01,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        fp16=True,
        logging_steps=logging_steps,
        num_train_epochs=EPOCHS,
        load_best_model_at_end=True) #added to load best model


    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=downsampled_dataset["train"],
        eval_dataset=downsampled_dataset["test"],
        data_collator=data_collator)

    trainer.train()

    trainer.save_state() #save training state (after loading best model)

    model_path = model_checkpoint + "_finetuned" #save model

    trainer.save_model(model_path)
    

print("---------------------- ALL DONE --------------------")
