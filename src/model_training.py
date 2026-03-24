import os
import pandas as pd
import joblib
from sklearn.model_selection import RandomizedSearchCV 
import lightgbm as lgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src.logger import get_logger
from src.custom_exception import CustomException
from config.paths_config import *
from config.model_params import *
from utils.common_functions import load_data
from sklearn.metrics import classification_report, confusion_matrix
import mlflow
import mlflow.sklearn


logger = get_logger(__name__)


class ModelTraining:
    def __init__(self, train_path, test_path, model_output_path):
        self.train_path = train_path
        self.test_path = test_path
        self.model_output_path = model_output_path

        self.params_dist = LIGHTGM_PARAMS
        self.random_search_params = RANDOM_SEARCH_PARMS

        # ✅ Explicit MLflow configuration (CRITICAL FIX)
        self.tracking_uri = "sqlite:///mlflow.db"
        self.artifact_location = os.path.abspath("mlruns")

    def configure_mlflow(self):
        """Configure MLflow tracking and experiment"""
        mlflow.set_tracking_uri(self.tracking_uri)

        experiment_name = "Hotel_Booking_Cancellation"

        mlflow.set_experiment(experiment_name)

        logger.info(f"MLflow Tracking URI: {mlflow.get_tracking_uri()}")
        logger.info(f"MLflow Artifact Location: {self.artifact_location}")

    def load_and_split_data(self):
        try:
            logger.info(f"Loading training data from {self.train_path}")
            train_df = load_data(self.train_path)

            logger.info(f"Loading test data from {self.test_path}")
            test_df = load_data(self.test_path)

            X_train = train_df.drop(columns=["booking_status"])
            y_train = train_df["booking_status"]

            X_test = test_df.drop(columns=["booking_status"])
            y_test = test_df["booking_status"]

            logger.info("Data split completed successfully")
            return X_train, y_train, X_test, y_test

        except Exception as e:
            logger.error(f"Error in data loading: {str(e)}", exc_info=True)
            raise CustomException(f"Data processing failed: {str(e)}") from e

    def train_lgbm(self, x_train, y_train):
        try:
            logger.info("Initializing LightGBM model")

            lgbm_model = lgb.LGBMClassifier(
                random_state=self.random_search_params["random_state"]
            )

            logger.info("Starting RandomizedSearchCV")

            random_search = RandomizedSearchCV(
                estimator=lgbm_model,
                param_distributions=self.params_dist,
                n_iter=self.random_search_params["n_iter"],
                cv=self.random_search_params["cv"],
                n_jobs=self.random_search_params["n_jobs"],
                verbose=self.random_search_params["verbose"],
                random_state=self.random_search_params["random_state"],
                scoring=self.random_search_params["scoring"]
            )

            random_search.fit(x_train, y_train)

            best_model = random_search.best_estimator_
            best_params = random_search.best_params_

            logger.info(f"Best Parameters: {best_params}")

            return best_model, best_params

        except Exception as e:
            logger.error(f"Model training failed: {str(e)}", exc_info=True)
            raise CustomException(f"Training failed: {str(e)}") from e

    def evaluate_model(self, model, x_test, y_test):
        try:
            logger.info("Evaluating model")

            y_pred = model.predict(x_test)

            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, pos_label="Canceled")
            recall = recall_score(y_test, y_pred, pos_label="Canceled")
            f1 = f1_score(y_test, y_pred, pos_label="Canceled")

            logger.info("\n" + classification_report(
                y_test, y_pred,
                target_names=['Not_Canceled', 'Canceled'],
                digits=4
            ))

            cm = confusion_matrix(y_test, y_pred)
            logger.info(f"Confusion Matrix:\n{cm}")

            return {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1
            }

        except Exception as e:
            logger.error(f"Evaluation failed: {str(e)}", exc_info=True)
            raise CustomException(f"Evaluation failed: {str(e)}") from e

    def save_model(self, model):
        try:
            os.makedirs(os.path.dirname(self.model_output_path), exist_ok=True)
            joblib.dump(model, self.model_output_path)

            logger.info(f"Model saved at: {self.model_output_path}")

        except Exception as e:
            logger.error(f"Model saving failed: {str(e)}", exc_info=True)
            raise CustomException(f"Save failed: {str(e)}") from e

    def run(self):
        try:
            # ✅ Configure MLflow FIRST
            self.configure_mlflow()

            with mlflow.start_run(run_name="lgbm_random_search") as run:

                logger.info(f"MLflow Run ID: {run.info.run_id}")

                # Log datasets
                mlflow.log_artifact(self.train_path, artifact_path="datasets/train")
                mlflow.log_artifact(self.test_path, artifact_path="datasets/test")

                # Pipeline execution
                x_train, y_train, x_test, y_test = self.load_and_split_data()
                model, best_params = self.train_lgbm(x_train, y_train)

                metrics = self.evaluate_model(model, x_test, y_test)

                self.save_model(model)

                # Log model + artifacts
                mlflow.log_artifact(self.model_output_path, artifact_path="model_artifacts")

                mlflow.sklearn.log_model(model, artifact_path="model")

                # Log parameters and metrics
                mlflow.log_params(best_params)
                mlflow.log_metrics(metrics)

                logger.info("Training pipeline completed successfully")

        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
            raise CustomException(f"Pipeline failed: {str(e)}") from e


if __name__ == "__main__":
    trainer = ModelTraining(
        PROCESSED_TRAIN_FILE_PATH,
        PROCESSED_TEST_FILE_PATH,
        MODEL_OUTPUT_PATH
    )
    trainer.run()