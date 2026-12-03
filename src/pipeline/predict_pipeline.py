
import numpy as np
import pandas as pd

from pathlib import Path
from dataclasses import dataclass
from scipy.sparse import issparse

from src.utils import load_object


@dataclass
class PredictionConfig:

    model_path: Path = Path("artifacts/model.pkl")

    preprocessor_path: Path = Path(
        "artifacts/preprocessor.pkl"
    )


class PredictPipeline:

    def __init__(self):

        self.config = PredictionConfig()

    def predict(self, features):

        try:

            # Load trained model
            model = load_object(
                self.config.model_path
            )

            # Load fitted preprocessing object
            preprocessor = load_object(
                self.config.preprocessor_path
            )

            # Transform incoming student data
            transformed_data = preprocessor.transform(
                features
            )

            # Convert sparse matrix if necessary
            if issparse(transformed_data):
                transformed_data = transformed_data.toarray()

            # Predict Mathematics score
            predictions = model.predict(
                transformed_data
            )

            return predictions

        except Exception as e:

            raise RuntimeError(
                f"Prediction failed: {e}"
            ) from e


class CustomData:

    def __init__(
        self,
        gender: str,
        race_ethnicity: str,
        parental_level_of_education: str,
        lunch: str,
        test_preparation_course: str,
        reading_score: float,
        writing_score: float
    ):

        self.gender = gender
        self.race_ethnicity = race_ethnicity
        self.parental_level_of_education = (
            parental_level_of_education
        )
        self.lunch = lunch
        self.test_preparation_course = (
            test_preparation_course
        )
        self.reading_score = reading_score
        self.writing_score = writing_score

    def get_data_as_data_frame(self):

        if not 0 <= self.reading_score <= 100:
            raise ValueError(
                "Reading score must be between 0 and 100"
            )

        if not 0 <= self.writing_score <= 100:
            raise ValueError(
                "Writing score must be between 0 and 100"
            )

        custom_data = {
            "gender": [self.gender],

            "race_ethnicity": [
                self.race_ethnicity
            ],

            "parental_level_of_education": [
                self.parental_level_of_education
            ],

            "lunch": [self.lunch],

            "test_preparation_course": [
                self.test_preparation_course
            ],

            "reading_score": [
                self.reading_score
            ],

            "writing_score": [
                self.writing_score
            ]
        }

        return pd.DataFrame(custom_data)
