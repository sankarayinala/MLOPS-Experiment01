from src.data_ingestion import DataIngestion
from src.data_processing import DataProcessor
from src.model_training import ModelTraining
from utils.common_functions import read_yaml_file
from config.paths_config import *

if __name__ == "__main__":
    
    # Load config once
    config = read_yaml_file(CONFIG_PATH)
    
    ## Data ingestion
    data_ingestion = DataIngestion(config)        # ← Pass the dict, not the function call
    data_ingestion.run()

    ## Data processing
    processor = DataProcessor(
        TRAIN_FILE_PATH, 
        TEST_FILE_PATH, 
        PROCESSED_DIR, 
        CONFIG_PATH
    )
    processor.process()

    ## Model Training
    trainer = ModelTraining(
        PROCESSED_TRAIN_FILE_PATH,
        PROCESSED_TEST_FILE_PATH,
        MODEL_OUTPUT_PATH
    )
    trainer.run()