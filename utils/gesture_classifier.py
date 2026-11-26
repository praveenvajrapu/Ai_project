"""
Gesture Classifier using Scikit-learn Machine Learning Model.

Loads the trained Random Forest model and provides predictions and confidence
scores for the fixed-size 126-feature landmark vectors.
"""

import os
from typing import Optional, Tuple, Dict, Any
import numpy as np
import joblib

from .resource_utils import get_resource_path


class GestureClassifier:
    """
    Loads and runs inference with the trained RandomForest gesture classifier.
    """

    def __init__(self, model_path: str = "gesture_model.pkl"):
        self.model_path = model_path
        self.model = None
        self.metadata: Dict[str, Any] = {}
        self.is_loaded = False
        self.load_error: Optional[str] = None

        if model_path:
            self.load_model(model_path)

    def load_model(self, model_path: str) -> Tuple[bool, str]:
        """
        Load a trained model and its metadata from disk using Joblib.

        Args:
            model_path: File path to gesture_model.pkl.

        Returns:
            Tuple of (success: bool, message: str)
        """
        self.model_path = model_path
        self.model = None
        self.metadata = {}
        self.is_loaded = False
        self.load_error = None

        found_path = get_resource_path(model_path)
        if not os.path.exists(found_path) or not os.path.isfile(found_path):
            # Try secondary search paths
            search_paths = [
                model_path,
                os.path.join("models", os.path.basename(model_path)),
                get_resource_path(os.path.join("models", os.path.basename(model_path))),
            ]
            for p in search_paths:
                resolved = get_resource_path(p)
                if os.path.exists(resolved) and os.path.isfile(resolved):
                    found_path = resolved
                    break

        if not os.path.exists(found_path) or not os.path.isfile(found_path):
            self.load_error = f"Model file not found at: {model_path}"
            return False, self.load_error

        try:
            loaded_payload = joblib.load(found_path)

            if isinstance(loaded_payload, dict) and "model" in loaded_payload:
                self.model = loaded_payload["model"]
                self.metadata = loaded_payload.get("metadata", {})
            else:
                self.model = loaded_payload
                self.metadata = getattr(self.model, "metadata", {})

            # Validate model has predict and predict_proba methods
            if not hasattr(self.model, "predict_proba"):
                self.load_error = "Loaded model does not support predict_proba."
                self.model = None
                return False, self.load_error

            self.is_loaded = True
            classes = list(getattr(self.model, "classes_", []))
            return True, f"Model loaded successfully from {found_path}. Classes: {classes}"

        except Exception as e:
            self.load_error = f"Failed to deserialize model: {str(e)}"
            self.model = None
            self.is_loaded = False
            return False, self.load_error

    def predict(self, feature_vector: Optional[np.ndarray]) -> Tuple[Optional[int], float]:
        """
        Predict the gesture finger count and confidence score.

        Args:
            feature_vector: 126-D numpy array or None if no hand detected.

        Returns:
            Tuple of (predicted_class: Optional[int], confidence: float).
            Returns (None, 0.0) if no features or model is not loaded.
        """
        if not self.is_loaded or self.model is None or feature_vector is None:
            return None, 0.0

        try:
            arr = np.asarray(feature_vector, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)

            # Check expected features
            expected_features = getattr(self.model, "n_features_in_", 126)
            if arr.shape[1] != expected_features:
                return None, 0.0

            probabilities = self.model.predict_proba(arr)[0]
            best_idx = int(np.argmax(probabilities))
            confidence = float(probabilities[best_idx])
            predicted_class = int(self.model.classes_[best_idx])

            return predicted_class, confidence

        except Exception:
            return None, 0.0

    def get_classes(self) -> list:
        """Return the list of classes supported by the model."""
        if self.is_loaded and self.model is not None:
            return list(getattr(self.model, "classes_", []))
        return []
