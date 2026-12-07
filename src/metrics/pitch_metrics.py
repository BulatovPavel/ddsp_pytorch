"""
Метрики точности высоты тона.
Сравнивает f0-контуры входного и выходного аудио.
"""
import numpy as np
import librosa

def extract_f0(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Извлекает основной тон с помощью librosa.pyin.
    Возвращает f0 в Гц (для невокализованных кадров NaN).
    """
    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7'),
        sr=sr,
    )
    return f0


def compute_pitch_metrics(
    audio_ref: np.ndarray,
    audio_gen: np.ndarray,
    sr: int,
    cents_threshold: float = 50.0,
) -> dict:
    """
    Вычисляет MAE в центах, точность (доля кадров с ошибкой <= threshold),
    корреляцию Пирсона между f0-контурами.
    Оба аудио должны иметь одинаковую длину (или будут обрезаны).
    """
    # Выравниваем длину
    min_len = min(len(audio_ref), len(audio_gen))
    audio_ref = audio_ref[:min_len]
    audio_gen = audio_gen[:min_len]

    f0_ref = extract_f0(audio_ref, sr)
    f0_gen = extract_f0(audio_gen, sr)

    # Оставляем только кадры, где оба f0 определены (voiced)
    mask = np.isfinite(f0_ref) & np.isfinite(f0_gen)
    if not np.any(mask):
        return {
            "mae_cents": float('nan'),
            "pitch_accuracy": float('nan'),
            "correlation": float('nan'),
            "voiced_frames": 0,
        }

    f0_ref_v = f0_ref[mask]
    f0_gen_v = f0_gen[mask]

    # Ошибка в центах
    cents_error = 1200 * np.abs(np.log2(f0_gen_v / f0_ref_v))
    mae_cents = np.mean(cents_error)

    # Точность
    accuracy = np.mean(cents_error <= cents_threshold)

    # Корреляция (в логарифмической шкале)
    log_f0_ref = np.log2(f0_ref_v)
    log_f0_gen = np.log2(f0_gen_v)
    corr = np.corrcoef(log_f0_ref, log_f0_gen)[0, 1]

    return {
        "mae_cents": float(mae_cents),
        "pitch_accuracy": float(accuracy),
        "correlation": float(corr),
        "voiced_frames": int(np.sum(mask)),
    }

def compute_pitch_metrics_from_file(
    gen_file: str,
    ref_file: str,
    sr: int,
    cents_threshold: float = 50.0,
) -> dict:
    """
    Вычисляет метрики тональности для двух аудиофайлов.
    """
    try:
        audio_ref, _ = librosa.load(ref_file, sr=sr)
        audio_gen, _ = librosa.load(gen_file, sr=sr)

    except Exception as e:
        print(f"Ошибка при загрузке файлов {ref_file} или {gen_file}: {e}")
        return {
            "mae_cents": float('nan'),
            "pitch_accuracy": float('nan'),
            "correlation": float('nan'),
            "voiced_frames": 0,
        }

    return compute_pitch_metrics(
        audio_ref=audio_ref,
        audio_gen=audio_gen,
        sr=sr,
        cents_threshold=cents_threshold,
    )
def compute_pitch_metrics_from_dir(
    gen_dir: str,
    ref_dir: str,
    sr: int,
    cents_threshold: float = 50.0,
) -> dict:
    print(f"Вычисление метрик тональности для директорий:\nСгенерированные: {gen_dir}\nРеференсные: {ref_dir}")
    """
    Вычисляет метрики тональности для всех пар аудиофайлов в двух директориях.
    Предполагается, что имена файлов совпадают.
    """
    import os
    import tqdm
    metrics_list = []
    for file_name in tqdm.tqdm(os.listdir(gen_dir)):
        if file_name.endswith(".wav"):
            gen_file = os.path.join(gen_dir, file_name)
            ref_file = os.path.join(ref_dir, file_name)
            if os.path.exists(ref_file):
                metrics = compute_pitch_metrics_from_file(
                    gen_file=gen_file,
                    ref_file=ref_file,
                    sr=sr,
                    cents_threshold=cents_threshold,
                )
                metrics_list.append(metrics)

    # Усредняем метрики по всем файлам
    if not metrics_list:
        return {
            "mae_cents": float('nan'),
            "pitch_accuracy": float('nan'),
            "correlation": float('nan'),
            "voiced_frames": 0,
        }

    mae_cents_avg = np.nanmean([m["mae_cents"] for m in metrics_list])
    accuracy_avg = np.nanmean([m["pitch_accuracy"] for m in metrics_list])
    correlation_avg = np.nanmean([m["correlation"] for m in metrics_list])
    voiced_frames_total = sum(m["voiced_frames"] for m in metrics_list)

    return {
        "mae_cents": float(mae_cents_avg),
        "pitch_accuracy": float(accuracy_avg),
        "correlation": float(correlation_avg),
        "voiced_frames": int(voiced_frames_total),
    }