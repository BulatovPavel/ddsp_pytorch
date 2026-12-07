"""
Парные спектральные метрики (LSD, MCD).
Ожидают выровненные аудио одинаковой длины (или обрезают до минимальной).
"""
import numpy as np
import librosa

def compute_lsd(audio_ref: np.ndarray, audio_gen: np.ndarray, sr: int, n_fft: int = 2048, hop_length: int = 512) -> float:
    """
    Log-Spectral Distance между двумя аудио.
    """
    # Обрезаем до одинаковой длины
    min_len = min(len(audio_ref), len(audio_gen))
    audio_ref = audio_ref[:min_len]
    audio_gen = audio_gen[:min_len]

    S_ref = np.abs(librosa.stft(audio_ref, n_fft=n_fft, hop_length=hop_length))
    S_gen = np.abs(librosa.stft(audio_gen, n_fft=n_fft, hop_length=hop_length))

    # Избегаем log(0)
    eps = 1e-10
    log_ref = 20 * np.log10(S_ref + eps)
    log_gen = 20 * np.log10(S_gen + eps)

    diff = np.abs(log_ref - log_gen)
    return float(np.mean(diff))


def compute_mcd(audio_ref: np.ndarray, audio_gen: np.ndarray, sr: int, n_mfcc: int = 13) -> float:
    """
    Mel-Cepstral Distortion.
    """
    # Обрезаем до одинаковой длины
    min_len = min(len(audio_ref), len(audio_gen))
    audio_ref = audio_ref[:min_len]
    audio_gen = audio_gen[:min_len]

    mfcc_ref = librosa.feature.mfcc(y=audio_ref, sr=sr, n_mfcc=n_mfcc)
    mfcc_gen = librosa.feature.mfcc(y=audio_gen, sr=sr, n_mfcc=n_mfcc)

    # Приводим к одинаковому числу кадров
    min_frames = min(mfcc_ref.shape[1], mfcc_gen.shape[1])
    mfcc_ref = mfcc_ref[:, :min_frames]
    mfcc_gen = mfcc_gen[:, :min_frames]

    diff = np.linalg.norm(mfcc_ref - mfcc_gen, axis=0)
    alpha = 10 * np.sqrt(2) / np.log(10)  # перевод в децибелы
    return float(alpha * np.mean(diff))