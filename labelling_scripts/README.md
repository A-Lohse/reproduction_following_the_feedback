# Topic labeling and classification

This directory documents the topic classification procedure used in *Feedback-Aligned Issue Attention among Politicians on Social Media*. The statistical analyses use the resulting multilabel predictions, supplied in `../data/topic_prediction.csv`. Running the classification code is not required to reproduce the statistical results.

## 1. Workflow

| File | Purpose |
|---|---|
| `final_sample_handlabel.ipynb` | Selects posts for manual topic annotation using keyword-based and random sampling. |
| `predict_topic_create_dataset.py` | Processes the manual annotations and constructs the training, validation, and test datasets. |
| `finetune_script.py` | Adapts pretrained language models to the corpus through masked language modeling. |
| `predict_topic_train_multilabel.py` | Trains multilabel topic classifiers using the original and corpus-adapted language models. |
| `predict_topic_eval_multilabel.py` | Evaluates trained classifiers on the validation and test datasets. |
| `predict_topic_eval_metrics.ipynb` | Summarizes aggregate and topic-specific classification performance reported in Appendix Tables A3 and A4. Saved outputs include the evaluation results. |
| `predict_topic_inference_multilabel.py` | Applies a trained classifier to the Facebook posts and exports the topic predictions. |

### Sampling and annotation

The sampling notebook selects 250 posts for each of the 15 substantive topics, assigning posts to the topic with the largest number of matching keywords when that count exceeds one and breaking ties randomly. An additional 3,750 posts are sampled randomly from the remaining corpus, yielding 7,500 posts for manual annotation. The sampling seed is 42.

The dataset construction script uses the first 6,000 manually annotated posts as the initial training set and the remaining 1,500 as the initial test set. Test posts are retained when at least two of the three annotators assign identical sets of topic labels. A random 20% of the initial training set is reserved for validation (seed 0). The resulting datasets contain 4,800 training posts, 1,200 validation posts, and 1,456 test posts.

### Corpus adaptation and supervised training

Corpus adaptation uses the texts of Facebook posts and comments authored by politicians. Tokenized texts are concatenated and divided into sequences of 128 tokens. Approximately 90% of these sequences are used for training and 10% for validation (seed 42). The supplied adaptation script uses a token-masking probability of 0.15, a learning rate of 2e-5, a batch size of 64, and 10 epochs.

The supervised classifier has 16 output categories (15 substantive topics and one non-topical category). Texts are tokenized with a maximum sequence length of 512. Supervised training uses weighted binary cross-entropy, with normalized inverse label frequencies calculated across the retained manually labeled training, validation, and test datasets. The learning rate is 5e-5, the batch size is 8, and models are trained for 10 epochs. Validation and checkpoint saving occur every ten training steps, retaining the checkpoint with the lowest validation loss.

The supplied training scripts specify the active model configurations; the evaluation notebook also records results for BotXO configurations not enabled in the supplied training loops.

### Evaluation and inference

The selected model is the corpus-adapted `chcaa/dfm-encoder-large-v1`, identified as `finetuned_dfm-encoder-larger-v1` in the evaluation notebook and checkpoint naming convention. It achieves a sample-average F1 score of 0.710 on the validation set and 0.784 on the test set. Recall, precision, and F1 scores are available in the saved outputs of the evaluation notebook.

Topic indicators are assigned independently using a sigmoid probability threshold of 0.5 (inclusive). The inference script exports logits, probabilities, and binary topic assignments linked by post identifier. Its binary prediction output is named `topic_prediciton.csv`; the corresponding replication input is `../data/topic_prediction.csv`.

## 2. Inputs and data availability

| Input | Purpose |
|---|---|
| `final_clean.csv` | Original post texts used for sampling and corpus adaptation. |
| `politician_comments.csv` | Comments authored by politicians, used for corpus adaptation. |
| `final_topics.json` | Topic definitions and keywords used for sampling. |
| `topic_words_counts.csv` | Cached keyword counts used by the sampling notebook; these can be recomputed from the original texts and keyword definitions. |
| `handlabelled topics.csv` | Manually annotated posts, including text and annotator-specific labels in the original sample order. |
| `predict_topic_dataset_split/` | Hugging Face dataset containing the training, validation, and test splits constructed by the dataset creation script. |
| Pretrained, corpus-adapted, and supervised model checkpoints | Model initialization, evaluation, and inference. |
| `val_metrics.txt` and `test_metrics.txt` | Evaluation outputs read by the metrics notebook. |
| Text-bearing `posts.parquet` | Original corpus used for classifier inference; distinct from the text-free dataset in the replication package. |

The original Facebook texts and text-bearing manual annotations are not publicly distributed. The keyword definitions, cached counts, serialized training datasets, trained checkpoints, and standalone evaluation metric files are not included. Aggregate evaluation results are available in the saved notebook outputs, and the final topic taxonomy is reported in the manuscript appendix. The individual-post display output in the sampling notebook is omitted.

## 3. Software and execution

`requirements.txt` lists dependencies of the classification scripts and notebooks. Exact historical package versions are unavailable; the list is a dependency inventory, not a version-locked environment. The code uses historical Hugging Face APIs (including `datasets.load_metric` and the original `Trainer` interfaces), which may require older compatible releases.

The scripts and notebooks use the project-specific `ppfb` module, primarily `ProjectPaths`, to resolve input and output directories. This module is not included. Execution requires equivalent path configuration, access to the original inputs, and appropriate computational resources for transformer training. Corpus-adaptation training uses FP16. The dataset construction script writes the serialized dataset only when `SAVE` is set to `True`; the sampling notebook can recompute cached keyword counts when `rerun` is set to `True`. Evaluation and inference require the appropriate saved checkpoints and model/tokenizer selections.

These materials document the original classification procedure rather than provide a standalone classifier retraining pipeline. The statistical replication pipeline is described in the main `README.md` and runs independently of the classification environment using the included post-level metadata and topic predictions.
