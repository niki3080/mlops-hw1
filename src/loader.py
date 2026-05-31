import logging
import os

import pandas as pd


logger = logging.getLogger(__name__)

DROP_COLUMNS = ['name_1', 'name_2', 'street', 'post_code']


def load_input_file(file_path):
    logger.info('Loading input file: %s', file_path)
    input_df = pd.read_csv(file_path).drop(columns=DROP_COLUMNS)
    logger.info('Input file loaded. Shape: %s', input_df.shape)
    return input_df


def load_train_file(file_path='./train_data/train.csv'):
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Train file not found: {file_path}. "
            "Download train.csv and place it into ./train_data."
        )
    
    logger.info('Loading train file: %s', file_path)
    train_df = pd.read_csv(file_path).drop(columns=DROP_COLUMNS)
    logger.info('Train file loaded. Shape: %s', train_df.shape)
    return train_df