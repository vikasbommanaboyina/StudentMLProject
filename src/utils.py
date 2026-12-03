
import pickle
from pathlib import Path


def save_object(file_path, obj):
    """
    Save a Python object to a file using pickle.
    """

    try:
        path = Path(file_path)

        # Create parent directory if necessary
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save the object
        with path.open("wb") as file:
            pickle.dump(obj, file)

        print(f"Object saved successfully: {path}")

    except Exception as e:
        raise RuntimeError(
            f"Could not save object: {e}"
        ) from e
def load_object(file_path):
    """
    Load a saved Python object.
    """

    try:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"File not found: {path}"
            )

        with path.open("rb") as file:
            return pickle.load(file)

    except Exception as e:
        raise RuntimeError(
            f"Could not load object: {e}"
        ) from e
