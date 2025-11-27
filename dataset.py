# dataset.py

import os
import pandas as pd
import numpy as np
from oml import datasets as d

def create_df(data_dir: str, n_train: int, n_val: int) -> (pd.DataFrame, pd.DataFrame):
    """
    Generates training and validation dataframes based on file naming conventions.

    Args:
        data_dir: The root directory where images are stored.
        n_train: The number of identity pairs for training.
        n_val: The number of identity pairs for validation.

    Returns:
        A tuple containing the training and validation pandas DataFrames.
    """
    def generate_data(start_idx, num_pairs, split, is_query_gallery=False):
        end_idx = start_idx + num_pairs
        labels = [i for i in range(start_idx, end_idx) for _ in range(2)]
        paths = [
            os.path.join(data_dir, f"{'t' if j % 2 == 0 else 'f'}_{i}.jpg")
            for i in range(start_idx, end_idx) for j in range(2)
        ]
        modalities = ['T' if j % 2 == 0 else 'F' for j in range(2 * num_pairs)]
        
        data = {
            'label': labels,
            'path': paths,
            'split': [split] * (2 * num_pairs),
            'modality': modalities
        }

        if is_query_gallery:
            data['is_query'] = [j % 2 == 0 for j in range(2 * num_pairs)]
            data['is_gallery'] = [j % 2 != 0 for j in range(2 * num_pairs)]
        else:
            data['is_query'] = [np.nan] * (2 * num_pairs)
            data['is_gallery'] = [np.nan] * (2 * num_pairs)
            
        return data

    train_data = generate_data(0, n_train, 'train')
    val_data = generate_data(n_train, n_val, 'validation', is_query_gallery=True)

    df_train = pd.DataFrame(train_data)
    df_val = pd.DataFrame(val_data)
    
    # Correct label mapping for validation set
    val_label_mapping = {label: i for i, label in enumerate(df_val['label'].unique())}
    df_val['label'] = df_val['label'].map(val_label_mapping)

    return df_train, df_val


def get_datasets(df_train: pd.DataFrame, df_val: pd.DataFrame, transform: callable):
    """
    Creates PyTorch Dataset objects for training and validation.
    """
    train_dataset = d.ImageLabeledDataset(df_train, transform=transform)
    val_dataset = d.ImageQueryGalleryLabeledDataset(df_val, transform=transform)
    return train_dataset, val_dataset