
import numpy as np
import pandas as pd

from pathlib import Path
from dataclasses import dataclass

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor
)

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from src.utils import save_object
from src.components.data_transformation import DataTransformation


@dataclass
class ModelTrainerConfig:

    trained_model_file_path: Path = Path(
        "artifacts/model.pkl"
    )


class ModelTrainer:

    def __init__(self):

        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):

        try:

            # 1. Separate input features and target

            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            print("Training features:", X_train.shape)
            print("Testing features:", X_test.shape)

            # 2. Define regression models and parameters

            models = {

                "Linear Regression": (
                    LinearRegression(),
                    {}
                ),

                "Decision Tree": (
                    DecisionTreeRegressor(random_state=42),
                    {
                        "max_depth": [None, 5, 10],
                        "min_samples_split": [2, 5]
                    }
                ),

                "Random Forest": (
                    RandomForestRegressor(random_state=42),
                    {
                        "n_estimators": [100, 200],
                        "max_depth": [None, 10],
                        "min_samples_leaf": [1, 2]
                    }
                ),

                "Gradient Boosting": (
                    GradientBoostingRegressor(random_state=42),
                    {
                        "n_estimators": [100, 200],
                        "learning_rate": [0.05, 0.1],
                        "max_depth": [2, 3]
                    }
                ),

                "AdaBoost": (
                    AdaBoostRegressor(random_state=42),
                    {
                        "n_estimators": [50, 100],
                        "learning_rate": [0.05, 0.1, 1.0]
                    }
                )
            }

            # 3. Train and tune each model

            model_results = []
            best_model = None
            best_model_name = None
            best_cv_rmse = float("inf")

            for model_name, (model, params) in models.items():

                print(f"\nTraining: {model_name}")

                grid_search = GridSearchCV(
                    estimator=model,
                    param_grid=params,
                    cv=5,
                    scoring="neg_root_mean_squared_error",
                    n_jobs=-1
                )

                grid_search.fit(X_train, y_train)

                current_cv_rmse = -grid_search.best_score_

                model_results.append({
                    "Model": model_name,
                    "CV_RMSE": current_cv_rmse,
                    "Best_Params": grid_search.best_params_
                })

                print("Best CV RMSE:", round(current_cv_rmse, 3))

                # Select model using training cross-validation only

                if current_cv_rmse < best_cv_rmse:

                    best_cv_rmse = current_cv_rmse
                    best_model = grid_search.best_estimator_
                    best_model_name = model_name

            # 4. Display model comparison

            results_df = pd.DataFrame(model_results)

            results_df = results_df.sort_values(
                by="CV_RMSE"
            )

            print("\nMODEL COMPARISON")
            print(results_df.to_string(index=False))

            results_df.to_csv(
                "artifacts/model_comparison.csv",
                index=False
            )

            # 5. Final evaluation on unseen testing data

            predictions = best_model.predict(X_test)

            r2 = r2_score(y_test, predictions)

            mae = mean_absolute_error(
                y_test,
                predictions
            )

            rmse = np.sqrt(
                mean_squared_error(y_test, predictions)
            )

            # 6. Save best model

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            print("\nBEST MODEL:", best_model_name)

            print("Final Test R2:", round(r2, 4))
            print("Final Test MAE:", round(mae, 4))
            print("Final Test RMSE:", round(rmse, 4))

            print("\nModel saved successfully!")

            return {
                "best_model": best_model_name,
                "cv_rmse": best_cv_rmse,
                "test_r2": r2,
                "test_mae": mae,
                "test_rmse": rmse
            }

        except Exception as e:

            raise RuntimeError(
                f"Model training failed: {e}"
            ) from e


if __name__ == "__main__":

    # 7. Transform training and testing data

    data_transformation = DataTransformation()

    train_arr, test_arr, _ = (
        data_transformation.initiate_data_transformation(
            train_path="artifacts/train.csv",
            test_path="artifacts/test.csv"
        )
    )

    # 8. Initialize model trainer

    model_trainer = ModelTrainer()

    # 9. Start model training

    model_trainer.initiate_model_trainer(
        train_arr,
        test_arr
    )
