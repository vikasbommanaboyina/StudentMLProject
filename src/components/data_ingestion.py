
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from sklearn.model_selection import train_test_split


@dataclass
class DataIngestionConfig:

    source_data_path: Path = Path("notebook/data/stud.csv")

    artifacts_dir: Path = Path("artifacts")

    raw_data_path: Path = Path("artifacts/data.csv")

    train_data_path: Path = Path("artifacts/train.csv")

    test_data_path: Path = Path("artifacts/test.csv")


class DataIngestion:

    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):

        try:
            # 1. Read the original dataset
            df = pd.read_csv(
                self.ingestion_config.source_data_path
            )

            print("Original Dataset:", df.shape)

            # 2. Validate expected columns
            required_columns = {
                "gender",
                "race_ethnicity",
                "parental_level_of_education",
                "lunch",
                "test_preparation_course",
                "math_score",
                "reading_score",
                "writing_score"
            }

            missing_columns = required_columns.difference(df.columns)

            if missing_columns:
                raise ValueError(
                    f"Missing columns: {missing_columns}"
                )

            # 3. Create artifacts directory
            self.ingestion_config.artifacts_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # 4. Save the original dataset
            df.to_csv(
                self.ingestion_config.raw_data_path,
                index=False
            )

            # 5. Split the dataset
            train_set, test_set = train_test_split(
                df,
                test_size=0.2,
                random_state=42
            )

            # 6. Save training and testing datasets
            train_set.to_csv(
                self.ingestion_config.train_data_path,
                index=False
            )

            test_set.to_csv(
                self.ingestion_config.test_data_path,
                index=False
            )

            print("Training Dataset:", train_set.shape)
            print("Testing Dataset:", test_set.shape)

            print("Data Ingestion Completed Successfully!")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            raise RuntimeError(
                f"Data ingestion failed: {e}"
            ) from e


if __name__ == "__main__":

    obj = DataIngestion()

    train_data, test_data = obj.initiate_data_ingestion()
