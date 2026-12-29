import os

from datasets import load_dataset

from src.data.tokenizer import process
from src.data.prepare import load_split_data, save_to_file

NUM_PROC= 8
DEFAULT_DATASET_NAME = "openwebtext"
BATCH_CNT=1024

def load_data(dataset_name=None):
    split_dataset = load_split_data(dataset_name if dataset_name else DEFAULT_DATASET_NAME, NUM_PROC)

    tokenized = split_dataset.map(
        process,
        remove_columns=['text'],
        desc="tokenized splits",
        num_proc=NUM_PROC
    )

    file_loc = os.path.join(os.path.dirname(__file__))
    save_to_file(tokenized, file_loc, BATCH_CNT)