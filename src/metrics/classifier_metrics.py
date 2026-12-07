"""
Метрики на основе классификатора тембра.
Пока заглушка — нужно реализовать загрузку модели и предсказания.
"""
import numpy as np
from pathlib import Path
from typing import List, Optional
import torch

class TimbreClassifier:
    """
    Обёртка для обученного классификатора музыкальных инструментов.
    Ожидает модель, которая принимает аудио и возвращает вероятности классов.
    """
    def __init__(self, model_path: Path, device: torch.device):
        self.device = device
        self.model_path = model_path
        self.model = self._load_model(model_path)

    def _load_model(self, model_path: Path):
        """
        Загружает модель. Пример для torch.jit:
        model = torch.jit.load(model_path, map_location=self.device)
        model.eval()
        return model
        """
        raise NotImplementedError("Необходимо реализовать загрузку классификатора.")

    def predict_proba(self, audio_windows: List[np.ndarray], sr: int) -> np.ndarray:
        """
        Принимает список окон аудио (numpy array) и возвращает матрицу вероятностей (N, C).
        """
        raise NotImplementedError("Необходимо реализовать метод predict_proba.")

    def evaluate(
        self,
        gen_windows: List[np.ndarray],
        target_class_idx: int,
        sr: int,
    ) -> dict:
        """
        Вычисляет метрики классификатора для сгенерированных окон.
        target_class_idx: индекс целевого класса.
        Возвращает accuracy и среднюю уверенность для целевого класса.
        """
        probs = self.predict_proba(gen_windows, sr)  # (N, C)
        pred_classes = np.argmax(probs, axis=1)
        accuracy = np.mean(pred_classes == target_class_idx)
        confidence = np.mean(probs[:, target_class_idx])
        return {
            "classifier_accuracy": float(accuracy),
            "classifier_confidence": float(confidence),
        }