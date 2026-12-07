import os
import torch
import librosa as li
import numpy as np
import soundfile as sf
from pathlib import Path
from ddsp.core import extract_pitch, extract_loudness
import yaml

# ==================== НАСТРОЙКИ ====================
MODEL_PATH = "export_1/ddsp_mymodel_pretrained.ts"
INPUT_AUDIO = "E:/Прога/Пет проекты/ml/test prjct/data/sks_string/string_acoustic_035-084-100.wav"
OUTPUT_AUDIO = "violin_as_flute_1.wav"
CONFIG_PATH = "config.yaml"
make_folder = True
INPUT_FOLDER = "E:\\Datasets/Bach10/Bach10 clarinet"
OUTPUT_FOLDER = "val_audio_violin/test_output"

# ==================== ЗАГРУЗКА КОНФИГА ====================
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

sampling_rate = config["preprocess"]["sampling_rate"]
block_size = config["preprocess"]["block_size"]

print(f"Sampling rate: {sampling_rate}")
print(f"Block size: {block_size}")

# ==================== ЗАГРУЗКА МОДЕЛИ ====================
print("\n[1] Загрузка модели...")
if not Path(MODEL_PATH).exists():
    print(f"ERROR: Модель не найдена: {MODEL_PATH}")
    print(f"Сначала запустите: python export.py --run runs/mymodel/")
    exit(1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# model = torch.jit.load(MODEL_PATH).to(device)
# model.eval()
# print(f"✓ Модель загружена")

# загрузка JIT-модели сразу на нужное устройство
map_loc = "cuda:0" if device.type == "cuda" else "cpu"
model = torch.jit.load(MODEL_PATH, map_location=map_loc)
model.to(device)
model.eval()

# после загрузки — проверка где параметры
try:
    p = next(model.parameters())
    print("Model param device:", p.device)
except StopIteration:
    print("Model has no parameters to inspect")



if make_folder:
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
else:
    OUTPUT_FOLDER = ''

print(INPUT_FOLDER)
for INPUT_AUDIO in os.listdir(INPUT_FOLDER):
    # ==================== ЗАГРУЗКА АУДИО ====================
    print(f"\n[2] Загрузка аудио: {INPUT_AUDIO}")
    PATH = INPUT_FOLDER + '/' + INPUT_AUDIO
    if not Path(PATH).exists():
        print(f"ERROR: Файл не найден: {INPUT_AUDIO}")
        exit(1)

    audio, sr = li.load(PATH, sr=sampling_rate)
    print(f"✓ Аудио загружено ({sr} Hz, {len(audio)} сэмплов, {len(audio)/sr:.2f} сек)")

    # ==================== ИЗВЛЕЧЕНИЕ ПАРАМЕТРОВ ====================
    print(f"\n[3] Извлечение pitch и loudness...")

    pitch = extract_pitch(audio, sampling_rate, block_size)
    print(f"✓ Pitch извлечён ({pitch.shape})")

    loudness = extract_loudness(audio, sampling_rate, block_size)
    print(f"✓ Loudness извлечён ({loudness.shape})")

    # ==================== НОРМАЛИЗАЦИЯ ГРОМКОСТИ ====================
    mean_loudness = config["data"].get("mean_loudness", 0)
    std_loudness = config["data"].get("std_loudness", 1)

    loudness_normalized = (loudness - mean_loudness) / std_loudness
    print(f"Mean loudness: {mean_loudness:.4f}, Std: {std_loudness:.4f}")

    # ==================== ПРЕОБРАЗОВАНИЕ В TENSOR ====================
    print(f"\n[4] Преобразование в тензоры...")

    pitch_tensor = torch.from_numpy(pitch).float().unsqueeze(0).unsqueeze(-1).to(device)
    loudness_tensor = torch.from_numpy(loudness_normalized).float().unsqueeze(0).unsqueeze(-1).to(device)

    print(f"Pitch tensor shape: {pitch_tensor.shape}")
    print(f"Loudness tensor shape: {loudness_tensor.shape}")

    # ==================== ИНФЕРЕНС ====================
    print(f"\n[5] Синтез звука (трансформация в флейту)...")

    with torch.no_grad():
        output = model(pitch_tensor, loudness_tensor)

    output = output.squeeze().cpu().numpy()
    print(f"✓ Синтез завершён ({output.shape})")

    # ==================== НОРМАЛИЗАЦИЯ И СОХРАНЕНИЕ ====================
    print(f"\n[6] Сохранение результата: {OUTPUT_AUDIO}")

    # Нормализация чтобы не было клипинга
    max_val = np.abs(output).max()
    if max_val > 1.0:
        output = output / max_val
        print(f"Нормализовано (max было {max_val:.3f})")

    # Сохранение
    sf.write(OUTPUT_FOLDER + '/' + INPUT_AUDIO, output, sampling_rate)
    print(f"✓ Файл сохранён")

    # ==================== СТАТИСТИКА ====================
    print(f"\n[7] Статистика:")
    print(f"Входящее аудио (скрипка): min={audio.min():.4f}, max={audio.max():.4f}, mean={audio.mean():.4f}")
    print(f"Выходящее аудио (флейта): min={output.min():.4f}, max={output.max():.4f}, mean={output.mean():.4f}")
    print(f"Длительность: {len(output)/sampling_rate:.2f} сек")

    print(f"\n✅ ГОТОВО! Слушайте: {INPUT_AUDIO}")