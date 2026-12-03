
import numpy as np
import pandas as pd

from dataclasses import dataclass
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scipy.sparse import issparse

from src.utils import save_object


@dataclass
class DataTransformationConfig:

    preprocessor_obj_file_path: Path = Path(
        "artifacts/preprocessor.pkl"
    )


class DataTransformation:

    def __init__(self):

        self.data_transformation_config = (
            DataTransformationConfig()
        )

    def get_data_transformer_object(self):
        """
        Creates numerical and categorical preprocessing pipelines.
        """

        try:

            numerical_columns = [
                "writing_score",
                "reading_score"
            ]

            categorical_columns = [
                "gender",
                "race_ethnicity",
                "parental_level_of_education",
                "lunch",
                "test_preparation_course"
            ]

            # Numerical pipeline
            num_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="median")
                    ),
                    (
                        "scaler",
                        StandardScaler()
                    )
                ]
            )

            # Categorical pipeline
            cat_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "one_hot_encoder",
                        OneHotEncoder(handle_unknown="ignore")
                    ),
                    (
                        "scaler",
                        StandardScaler(with_mean=False)
                    )
                ]
            )

            # Combine both pipelines
            preprocessor = ColumnTransformer(
                transformers=[
                    (
                        "num_pipeline",
                        num_pipeline,
                        numerical_columns
                    ),
                    (
                        "cat_pipeline",
                        cat_pipeline,
                        categorical_columns
                    )
                ]
            )

            return preprocessor

        except Exception as e:

            raise RuntimeError(
                f"Error creating preprocessor: {e}"
            ) from e

    def initiate_data_transformation(
        self,
        train_path,
        test_path
    ):

        try:

            # 1. Load training and testing datasets
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            print("Training data:", train_df.shape)
            print("Testing data:", test_df.shape)

            # 2. Separate target and input features
            target_column_name = "math_score"

            if target_column_name not in train_df.columns:
                raise ValueError(
                    "Target column math_score not found"
                )

            if target_column_name not in test_df.columns:
                raise ValueError(
                    "Target column math_score not found in test data"
                )

            X_train = train_df.drop(
                columns=[target_column_name]
            )

            y_train = train_df[target_column_name]

            X_test = test_df.drop(
                columns=[target_column_name]
            )

            y_test = test_df[target_column_name]

            # 3. Create preprocessing object
            preprocessing_obj = (
                self.get_data_transformer_object()
            )

            # 4. Fit on training data and transform
            X_train_transformed = (
                preprocessing_obj.fit_transform(X_train)
            )

            # 5. Only transform testing data
            X_test_transformed = (
                preprocessing_obj.transform(X_test)
            )

            # Handle sparse matrices
            if issparse(X_train_transformed):
                X_train_transformed = (
                    X_train_transformed.toarray()
                )

            if issparse(X_test_transformed):
                X_test_transformed = (
                    X_test_transformed.toarray()
                )

            # 6. Append target variable
            train_arr = np.column_stack(
                (
                    X_train_transformed,
                    y_train.to_numpy()
                )
            )

            test_arr = np.column_stack(
                (
                    X_test_transformed,
                    y_test.to_numpy()
                )
            )

            # 7. Save fitted preprocessing object
            preprocessor_path = (
                self.data_transformation_config
                .preprocessor_obj_file_path
            )

            save_object(
                file_path=preprocessor_path,
                obj=preprocessing_obj
            )

            print("Transformed training data:", train_arr.shape)
            print("Transformed testing data:", test_arr.shape)

            print("Data Transformation Completed!")

            return (
                train_arr,
                test_arr,
                preprocessor_path
            )

        except Exception as e:

            raise RuntimeError(
                f"Data transformation failed: {e}"
            ) from e


if __name__ == "__main__":

    obj = DataTransformation()

    train_arr, test_arr, preprocessor_path = (
        obj.initiate_data_transformation(
            train_path="artifacts/train.csv",
            test_path="artifacts/test.csv"
        )
    )

    print("Preprocessor location:", preprocessor_path)
