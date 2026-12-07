# src/embeddings.py
"""
Модуль для извлечения аудио-эмбеддингов с помощью предобученных моделей.

Поддерживаемые модели:
  - PANNs (Cnn14) — эмбеддинги размером 2048, обучены на AudioSet.
  - VGGish — эмбеддинги размером 128.
  - SPICE — pitch-инвариантные эмбеддинги (128), обучены на NSynth.

Для использования необходимо установить соответствующие библиотеки:
  - PANNs: pip install torchlibrosa (или использовать torch.hub)
  - VGGish: pip install torchvggish
  - SPICE: см. https://github.com/magenta/spice

По умолчанию используется PANNs (Cnn14).
"""

import logging
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch
import torchaudio        
from huggingface_hub import snapshot_download

# Настройка логгера
logger = logging.getLogger(__name__)


class EmbeddingExtractor:
    """Базовый класс для извлечения эмбеддингов из аудио."""

    def __init__(self, model_name: str = "panns", device: Optional[torch.device] = None):
        """
        Args:
            model_name: Название модели ('panns', 'vggish', 'spice').
            device: Устройство для вычислений ('cpu', 'cuda').
        """
        self.model_name = model_name.lower()
        self.device = device if device is not None else torch.device("cpu")
        self.model = None
        self.sample_rate = None  # Частота дискретизации, ожидаемая моделью
        self.pretrained_dir = Path("pretrained")  # или ваш путь

        self._load_model()

    def _load_model(self):
        """Загружает предобученную модель и устанавливает self.model, self.sample_rate."""
        if self.model_name == "panns":
            self._load_panns()
        elif self.model_name == "vggish":
            self._load_vggish()
        elif self.model_name == "spice":
            self._load_spice()
        else:
            raise ValueError(f"Неизвестная модель эмбеддингов: {self.model_name}")

    def _load_panns(self):
        """Загружает PANNs (Cnn14) с torch.hub или локально."""
        try:
            # Попытка загрузить через torch.hub
            self.model = torch.hub.load(
                "qiuqiangkong/panns_inference",
                "Cnn14",
                pretrained=True,
                device=self.device,
            )
            self.sample_rate = 16000
            logger.info("PANNs (Cnn14) загружена успешно.")
        except Exception as e:
            logger.error(f"Не удалось загрузить PANNs: {e}")
            raise

        # Переводим в режим оценки
        self.model.eval()

    def _load_vggish(self):
        self.model = torch.hub.load(
            "harritaylor/torchvggish",
            "vggish",
            trust_repo=True,
            device=self.device,
            postprocess=False,
        )
        self.model.eval()
        self.sample_rate = 16000
        logger.info("VGGish загружена через torch.hub.")

    # def _load_vggish(self):
    #     # Скачиваем репозиторий с Hugging Face в локальную папку (если ещё нет)
    #     local_dir = self.pretrained_dir / "torchvggish"
    #     if not local_dir.exists():
    #         snapshot_download(repo_id="harritaylor/torchvggish", local_dir=local_dir)

    #     # Загружаем модель через torch.hub с локального источника (без явного import vggish)
    #     self.model = torch.hub.load(
    #         repo_or_dir=str(local_dir),
    #         model='vggish',
    #         source='local',
    #         trust_repo=True,          # не обязательно, но безопасно
    #         device=self.device,
    #     )
    #     self.model.eval()
    #     self.model.to(self.device)
    #     self.sample_rate = 16000
    #     logger.info("VGGish загружена через Hugging Face (локальный torch.hub).")

    def _load_spice(self):
        """Загружает SPICE модель (pitch-инвариантные эмбеддинги)."""
        # Реализация зависит от конкретной библиотеки.
        # Ниже заглушка с инструкцией.
        raise NotImplementedError(
            "Загрузка SPICE пока не реализована. См. https://github.com/magenta/spice"
        )

    def extract(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Извлекает эмбеддинги для одного аудиофайла.

        Args:
            audio: Одномерный numpy массив с аудиосигналом.
            sr: Частота дискретизации аудио.

        Returns:
            numpy массив эмбеддингов (1, D) или (D,) в зависимости от модели.
        """
        if self.model is None:
            raise RuntimeError("Модель не загружена.")

        if self.model_name == "vggish":
            audio = np.asarray(audio, dtype=np.float32)
            with torch.no_grad():
                embeddings = self.model(audio, fs=sr)

            if embeddings.shape[0] == 0:
                raise ValueError("VGGish не смогла извлечь эмбеддинги: аудио слишком короткое.")

            return embeddings.mean(dim=0).cpu().numpy()

        # Приводим к моно и нужной частоте дискретизации
        if sr != self.sample_rate:
            logging.warning(
                f"Ресемплируем аудио с {sr} Гц до {self.sample_rate} Гц, как ожидает модель."
            )
            audio = torchaudio.functional.resample(
                torch.from_numpy(audio).float(), orig_freq=sr, new_freq=self.sample_rate
            ).numpy()

        # Преобразуем в тензор и добавляем размерности
        audio_tensor = torch.from_numpy(audio).float().to(self.device)  # (samples,)
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)  # (1, samples)

        with torch.no_grad():
            if self.model_name == "panns":
                # PANNs ожидает вход (batch, 1, samples)
                if audio_tensor.dim() == 2:
                    audio_tensor = audio_tensor.unsqueeze(1)  # (batch, 1, samples)
                embeddings = self.model(audio_tensor)  # (batch, 2048)
            elif self.model_name == "vggish":
                # torchvggish возвращает embeddings для батча
                embeddings = self.model(audio_tensor)  # (batch, 128)
            elif self.model_name == "spice":
                # SPICE обычно принимает waveform и возвращает embeddings
                # Здесь будет своя логика
                embeddings = self.model(audio_tensor)
            else:
                raise ValueError(f"Неизвестная модель: {self.model_name}")

        # Возвращаем как numpy, убирая batch размерность
        embeddings = embeddings.squeeze(0).cpu().numpy()
        return embeddings

    def extract_windows(
        self,
        windows: List[np.ndarray],
        sr: int,
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Извлекает эмбеддинги для списка окон аудио (батчами).

        Args:
            windows: Список numpy массивов (каждый длиной sr * win_len).
            sr: Частота дискретизации.
            batch_size: Размер батча для обработки.

        Returns:
            numpy массив формы (N, D), где N = len(windows), D - размерность эмбеддинга.
        """
        if not windows:
            return np.array([])

        if self.model_name == "vggish":
            all_embs = []

            for i in range(0, len(windows), batch_size):
                batch = windows[i : i + batch_size]
                batch_embs = []

                with torch.no_grad():
                    for window in batch:
                        audio = np.asarray(window, dtype=np.float32)
                        embeddings = self.model(audio, fs=sr)

                        if embeddings.shape[0] == 0:
                            raise ValueError(
                                "VGGish не смогла извлечь эмбеддинги: окно аудио слишком короткое."
                            )

                        batch_embs.append(embeddings.mean(dim=0).cpu().numpy())

                all_embs.append(np.stack(batch_embs))

            return np.vstack(all_embs)

        else:
            all_embs = []
            for i in range(0, len(windows), batch_size):
                batch = windows[i : i + batch_size]
                # Конвертируем в тензор
                batch_tensor = torch.stack(
                    [torch.from_numpy(w).float() for w in batch]
                ).to(self.device)  # (B, samples)

                if self.model_name == "panns":
                    batch_tensor = batch_tensor.unsqueeze(1)  # (B, 1, samples)

                with torch.no_grad():
                    if self.model_name == "panns":
                        embs = self.model(batch_tensor)  # (B, 2048)
                    elif self.model_name == "vggish":
                        embs = self.model(batch_tensor)  # (B, 128)
                    elif self.model_name == "spice":
                        embs = self.model(batch_tensor)
                    else:
                        raise ValueError(f"Неизвестная модель: {self.model_name}")

                all_embs.append(embs.cpu().numpy())

            return np.vstack(all_embs)