import os

from datasets import load_dataset
from tqdm.auto import tqdm

import numpy as np

def load_split_data(dataset_name, num_proc):

    dataset = load_dataset(dataset_name, num_proc=num_proc)

    split_dataset = dataset["train"].train_test_split(test_size=0.0005, seed=3407, shuffle=True)
    split_dataset["val"] = split_dataset.pop('test')
    return split_dataset

def save_to_file(tokenized_dataset, file_loc, batch_cnt):
    for split, data in tokenized_dataset:
        full_len = np.sum(data['len'], dtype=np.uint64)
        dtype = np.uint16

        filename = os.path.join(file_loc, f"{split}.bin")

        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(full_len,))

        idx = 0
        for batch_idx in tqdm(range(batch_cnt), desc=f"Writing to {filename}"):
            batch = data.shard(num_sharsd=batch_cnt, index=batch_idx, contiguous=True)
            arr_batch = np.concatenate(batch['ids'])
            arr[idx:idx + len(arr_batch)] = arr_batch

            idx += len(arr_batch)
        arr.flush()
