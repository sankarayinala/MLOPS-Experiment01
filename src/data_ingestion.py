import os
import sys

import yaml

# Add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import pandas as pd
from google.cloud import storage
from sklearn.model_selection import train_test_split
from src.logger import get_logger
from src.custom_exception import CustomException
from config.paths_config import *
from utils.common_functions import read_yaml_file


logger = get_logger(__name__)
class DataIngestion:
    def __init__(self, config_path: str = CONFIG_PATH):
        try:
            self.config = read_yaml_file(config_path)
            self.bucket_name = self.config['data_ingestion']['bucket_name']
            self.bucket_file_name = self.config['data_ingestion']['bucket_file_name']
            self.train_ratio = self.config['data_ingestion']['train_ratio']
        except Exception as e:
            logger.error(f"Error initializing DataIngestion: {e}")
            raise CustomException(f"Error initializing DataIngestion: {e}")

    def download_data_from_gcs(self):
        try:
            client = storage.Client()
            bucket = client.bucket(self.bucket_name)
            blob = bucket.blob(self.bucket_file_name)
            blob.download_to_filename(RAW_FILE_PATH)
            logger.info(f"Successfully downloaded data from GCS: {self.bucket_file_name}")
        except Exception as e:
            logger.error(f"Error downloading data from GCS: {e}")
            raise CustomException(f"Error downloading data from GCS: {e}")

    def split_data_into_train_test(self):
        try:
            df = pd.read_csv(RAW_FILE_PATH)
            train_df, test_df = train_test_split(df, test_size=1 - self.train_ratio, random_state=42)
            train_df.to_csv(TRAIN_FILE_PATH, index=False)
            test_df.to_csv(TEST_FILE_PATH, index=False)
            logger.info("Successfully split data into train and test sets.")
        except Exception as e:
            logger.error(f"Error splitting data into train and test sets: {e}")
            raise CustomException(f"Error splitting data into train and test sets: {e}")
        
if __name__ == "__main__":
    try:
        data_ingestion = DataIngestion()
        data_ingestion.download_data_from_gcs()
        data_ingestion.split_data_into_train_test()
    except CustomException as ce:
        logger.error(ce)

def __init__(self, config: dict):          # ← Change parameter name and type hint

    try:

        if isinstance(config, (str, os.PathLike)):
            config = read_yaml_file(config)
    
        self.config = config               # ← No more reading YAML here
        self.bucket_name = self.config['data_ingestion']['bucket_name']
        self.bucket_file_name = self.config['data_ingestion']['bucket_file_name']
        self.train_ratio = self.config['data_ingestion']['train_ratio']
        # ... other config extractions
        
        logger.info("DataIngestion initialized successfully")
        
    except Exception as e:
        logger.error(f"Error initializing DataIngestion: {e}")
        raise CustomException(f"Error initializing DataIngestion: {e}") from e