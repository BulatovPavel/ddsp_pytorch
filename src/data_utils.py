# src/data_utils.py
"""
Утилиты для работы с аудиофайлами: сбор списка файлов, загрузка, нарезка на окна.
"""

import logging
from pathlib import Path
from typing import List, Optional, Union

import librosa
import numpy as np

# Поддерживаемые расширения аудиофайлов
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".aiff", ".aif", ".ogg"}


# def setup_logging(level=logging.INFO):
#     """Настраивает базовое логирование (можно использовать в скриптах)."""
#     logging.basicConfig(
#         level=level,
#         format="%(asctime)s [%(levelname)s] %(message)s",
#         handlers=[logging.StreamHandler()],
#     )

def setup_logging(log_file=None, level=logging.INFO):
    handlers = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
    )

def collect_audio_files(path: Union[str, Path]) -> List[Path]:
    """
    Возвращает отсортированный список аудиофайлов из файла или директории.

    Args:
        path: Путь к аудиофайлу или папке с аудиофайлами.

    Returns:
        Список объектов Path.

    Raises:
        FileNotFoundError: если путь не существует.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Путь не существует: {path}")

    if path.is_file():
        if path.suffix.lower() in AUDIO_EXTENSIONS:
            return [path]
        else:
            raise ValueError(f"Файл {path} не является поддерживаемым аудиоформатом")

    if path.is_dir():
        files = [f for f in path.iterdir() if f.suffix.lower() in AUDIO_EXTENSIONS]
        files = sorted(files)  # детерминированный порядок
        logging.info(f"Найдено {len(files)} аудиофайлов в {path}")
        return files

    raise ValueError(f"Путь {path} не является файлом или директорией")


def load_audio(
    path: Union[str, Path],
    sr: int,
    mono: bool = True,
    duration: Optional[float] = None,
) -> np.ndarray:
    """
    Загружает аудиофайл с помощью librosa.

    Args:
        path: Путь к аудиофайлу.
        sr: Целевая частота дискретизации.
        mono: Если True, преобразует в моно.
        duration: Если указано, обрезает аудио до заданной длины в секундах.

    Returns:
        Аудиосигнал как numpy array (1D, float в диапазоне [-1, 1]).
    """
    path = Path(path)
    try:
        audio, _ = librosa.load(path, sr=sr, mono=mono, duration=duration)
    except Exception as e:
        logging.error(f"Ошибка загрузки {path}: {e}")
        raise
    if len(audio) == 0:
        logging.warning(f"Пустой аудиофайл: {path}")
    return audio


def split_into_windows(
    audio: np.ndarray,
    sr: int,
    win_len: float,
    hop_len: float,
    pad_mode: str = "constant",
) -> List[np.ndarray]:
    """
    Нарезает аудио на окна фиксированной длины с перекрытием.

    Args:
        audio: Входной сигнал (1D numpy array).
        sr: Частота дискретизации.
        win_len: Длина окна в секундах.
        hop_len: Шаг между окнами в секундах.
        pad_mode: Режим дополнения для коротких файлов (по умолчанию 'constant').

    Returns:
        Список окон (каждое окно — np.ndarray длиной win_len * sr сэмплов).
    """
    win_samples = int(win_len * sr)
    hop_samples = int(hop_len * sr)

    if win_samples <= 0 or hop_samples <= 0:
        raise ValueError("win_len и hop_len должны быть положительными")

    # Если аудио короче окна, дополняем нулями
    if len(audio) < win_samples:
        padded = np.zeros(win_samples, dtype=audio.dtype)
        padded[: len(audio)] = audio
        return [padded]

    windows = []
    start = 0
    while start + win_samples <= len(audio):
        windows.append(audio[start : start + win_samples].copy())
        start += hop_samples
    # Если остался хвост меньше окна, можно дополнить его (опционально)
    # Здесь мы не добавляем хвост, чтобы избежать артефактов.
    return windows


def trim_silence(
    audio: np.ndarray,
    sr: int,
    top_db: float = 60,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """
    Удаляет тишину в начале и конце аудио (обёртка над librosa.effects.trim).
    Полезно перед нарезкой, чтобы окна не содержали только тишину.
    """
    return librosa.effects.trim(
        audio,
        top_db=top_db,
        frame_length=frame_length,
        hop_length=hop_length,
    )[0]


def save_audio(audio: np.ndarray, sr: int, path: Union[str, Path], normalize: bool = True):
    """
    Сохраняет аудио в файл. Если normalize=True, нормализует амплитуду к максимуму 1.0,
    чтобы избежать клиппинга.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if normalize:
        max_val = np.abs(audio).max()
        if max_val > 1.0:
            audio = audio / max_val
    try:
        import soundfile as sf

        sf.write(path, audio, sr)
    except ImportError:
        logging.error("Библиотека soundfile не установлена. Установите: pip install soundfile")
        raise
    except Exception as e:
        logging.error(f"Ошибка сохранения {path}: {e}")
        raise