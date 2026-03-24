import os
import pandas as pd
from src.logger import get_logger
from src.custom_exception import CustomException
from utils.common_functions import read_yaml_file,load_data
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import numpy as np
from imblearn.over_sampling import SMOTE
from config.paths_config import (
    TRAIN_FILE_PATH,
    TEST_FILE_PATH,
    PROCESSED_DIR,
    PROCESSED_TRAIN_FILE_PATH,
    PROCESSED_TEST_FILE_PATH,
    CONFIG_PATH
)

logger = get_logger(__name__)   


class DataProcessor:
    def __init__(self, train_path, test_path, processed_dir,config_path):
        self.train_path = train_path
        self.test_path = test_path
        self.processed_dir = processed_dir
        self.config_path = config_path

        self.config = read_yaml_file(config_path)

        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir )


    def preprocess_data(self, df):
        try:
            logger.info("Starting data preprocessing")

            logger.info("Dropping irrelevant columns")
            df.drop(columns=['Unnamed: 0', 'Booking_ID'],errors='ignore', inplace=True)
            df.drop_duplicates(inplace=True)

            cat_cols = self.config['data_processing']['categorical_columns']
            num_cols = self.config['data_processing']['numerical_columns']

            logger.info("Encoding categorical variables")
            label_encoder = LabelEncoder()
            mappings={}
            #for col in cat_cols:
               # df[col] = label_encoder.fit_transform(df[col])
              #  mappings[col] = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))

            for col in cat_cols:
                if col == "booking_status":
                    continue
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                mappings[col] = dict(zip(le.classes_, le.transform(le.classes_)))

            logger.info("Label  mappings are")
            for col,mapping in mappings.items():
                logger.info(f"{col} : {mapping}")
            
            logger.info("Doing Skewness Handling")
            skewness_threshold = self.config["data_processing"]["skewness_threshold"]
            skewness = df[num_cols].apply(lambda x:x.skew())

            skewed_columns = skewness[skewness > skewness_threshold].index.tolist()

            for column in skewed_columns:
                df[column] = np.log1p(df[column])
            return df 
        except Exception as e:
            logger.error(f"Error in preprocessing: {str(e)}", exc_info=True)
            raise CustomException(f"Error while processing data: {str(e)}") from e
        
    def balance_data(self,df):
        try:
            logger.info("Handling Imbalance Data")
            X = df.drop(columns=["booking_status"])
            y = df["booking_status"]


            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X, y)
            balanced_df = pd.DataFrame(X_resampled, columns=X.columns)
            balanced_df["booking_status"] = y_resampled
            logger.info("Data balanced successfully")
            return balanced_df
        except Exception as e:
            logger.error(f"Error in preprocessing: {str(e)}", exc_info=True)
            raise CustomException(f"Error while processing data: {str(e)}") from e
        
    def select_features(self,df):
        try:
            logger.info("Starting our Feature selection info")
            X= df.drop(columns=["booking_status"])
            y = df["booking_status"]

            model  = RandomForestClassifier(random_state=42)
            model.fit(X, y)

            feature_importances = model.feature_importances_
            feature_importances_df = pd.DataFrame({
                'feature': X.columns,
                'importance': feature_importances
            }).sort_values(by='importance', ascending=False)

            top_features = feature_importances_df.sort_values(by="importance", ascending=False)

            num_features_to_selct = self.config["data_processing"]["no_of_features"]
            
            top_10_features = top_features['feature'].head(num_features_to_selct).values
            logger.info(f" Logging top {num_features_to_selct} features")
            top_10_df = df[top_10_features.tolist() + ["booking_status"]]
            logger.info("Feature selection completed successfully")

            return top_10_df
        except Exception as e:
            logger.error(f"Error in preprocessing: {str(e)}", exc_info=True)
            raise CustomException(f"Error while processing data: {str(e)}") from e
        
    def save_data(self,df,file_path)        :
        try:
            logger.info(f"Saving data to processed folder {file_path}")
            df.to_csv(file_path, index = False)
            logger.info(f"Data saved successfully to {file_path}")
        except Exception as e:
            logger.error(f"Error in preprocessing: {str(e)}", exc_info=True)
            raise CustomException(f"Error while processing data: {str(e)}") from e
        
    def process(self):
        try:
            logger.info("Loading data from RAW directory")
            train_df = load_data(self.train_path)
            test_df = load_data(self.test_path)

            train_df = self.preprocess_data(train_df)
            test_df = self.preprocess_data(test_df)

            train_df = self.balance_data(train_df)
            ##test_df = self.balance_data(test_df)

            train_df = self.select_features(train_df)

            test_df = test_df[train_df.columns]
            self.save_data(train_df,PROCESSED_TRAIN_FILE_PATH)
            self.save_data(test_df,  PROCESSED_TEST_FILE_PATH)

            logger.info("Data processing completed successfully")
        except Exception as e:
            logger.error(f"Error in preprocessing: {str(e)}", exc_info=True)
            raise CustomException(f"Error while processing data: {str(e)}") from e



if __name__ == "__main__":
    processor = DataProcessor(TRAIN_FILE_PATH,TEST_FILE_PATH,PROCESSED_DIR,CONFIG_PATH)
    processor.process()

                    
            




        



