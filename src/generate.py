#!/usr/bin/env python3
"""
generate.py - Генерация аудио (timbre transfer) с помощью обученной DDSP модели.

Использует общие функции из src/data_utils.py.
"""


import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocess import preprocess_audio_batch

# Добавляем корень проекта в sys.path, чтобы импортировать ddsp и data_utils
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from ddsp.core import extract_pitch, extract_loudness
from ddsp.pitch import fit_pitch_for_instrument
from src.data_utils import collect_audio_files, load_audio, setup_logging


def load_config(config_path: Path) -> dict:
    """Загружает YAML-конфиг."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model(model_path: Path, device: torch.device) -> torch.jit.ScriptModule:
    """Загружает экспортированную JIT-модель DDSP."""
    if not model_path.exists():
        raise FileNotFoundError(f"Модель не найдена: {model_path}")

    map_location = "cuda:0" if device.type == "cuda" else "cpu"
    model = torch.jit.load(model_path, map_location=map_location)
    model.to(device)
    model.eval()
    logging.info(f"Модель загружена из {model_path} на устройство {device}")
    return model


def process_file(
    input_audio_path: Path,
    output_dir: Path,
    model: torch.jit.ScriptModule,
    config: dict,
    device: torch.device,
    suffix: str = "",
    skip_existing: bool = False,
    instrument_id: int = 0,
):
    """Обрабатывает один аудиофайл: извлекает параметры, синтезирует, сохраняет."""
    stem = input_audio_path.stem
    output_name = f"{stem}{suffix}.wav"
    output_path = output_dir / output_name

    if skip_existing and output_path.exists():
        logging.info(f"Пропуск (уже существует): {output_path}")
        return

    # Параметры из конфига
    sampling_rate = config["preprocess"]["sampling_rate"]
    block_size = config["preprocess"]["block_size"]

    # Загрузка аудио с помощью data_utils (уже в моно и с нужной sr)
    try:
        audio = load_audio(input_audio_path, sr=sampling_rate, mono=True)
    except Exception as e:
        logging.error(f"Ошибка загрузки {input_audio_path}: {e}")
        return

    if len(audio) == 0:
        logging.warning(f"Пустой аудиофайл: {input_audio_path}")
        return

    # Предупреждение для длинных файлов
    duration = len(audio) / sampling_rate
    if duration > 30.0:
        logging.warning(
            f"Файл {input_audio_path.name} длинный ({duration:.1f} сек). "
            "Может потребоваться много памяти."
        )

    logging.info(f"Обработка {input_audio_path.name} (длительность {duration:.2f} сек)")

    # Извлечение pitch и loudness
    try:
        pitch = extract_pitch(audio, sampling_rate, block_size)
        loudness = extract_loudness(audio, sampling_rate, block_size)
    except Exception as e:
        logging.error(f"Ошибка извлечения параметров для {input_audio_path}: {e}")
        return

    # # Нормализация громкости
    # mean_loudness = config["data"].get("mean_loudness", 0.0)
    # std_loudness = config["data"].get("std_loudness", 1.0)
    # if std_loudness == 0:
    #     std_loudness = 1e-8
    # loudness_normalized = (loudness - mean_loudness) / std_loudness
    loudness_normalized = loudness

    # Тензоры
    pitch = fit_pitch_for_instrument(pitch, config, instrument_id)
    pitch_tensor = torch.from_numpy(pitch).float().unsqueeze(0).unsqueeze(-1).to(device)
    loudness_tensor = (
        torch.from_numpy(loudness_normalized).float().unsqueeze(0).unsqueeze(-1).to(device)
    )

    # Инференс
    with torch.no_grad():
        try:
            class_id = torch.tensor([instrument_id], dtype=torch.long, device=device)
            output = model(pitch_tensor, loudness_tensor, class_id)
        except Exception as e:
            raise e
            logging.error(f"Ошибка инференса для {input_audio_path}: {e}")
            return

    output = output.squeeze().cpu().numpy()

    # Нормализация для предотвращения клиппинга
    max_val = np.abs(output).max()
    if max_val > 1.0:
        output = output / max_val
        logging.debug(f"Нормализовано (max было {max_val:.3f}) для {input_audio_path.name}")

    # Сохранение
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import soundfile as sf

        sf.write(output_path, output, sampling_rate)
        logging.info(f"Сохранено: {output_path}")
    except Exception as e:
        logging.error(f"Ошибка сохранения {output_path}: {e}")

def process_preprocessed(
    input_folder: Path,
    output_dir: Path,
    model,
    config: dict,
    device: torch.device,
    suffix: str = "",
    skip_existing: bool = False,
    instrument_id: int = 0,
):
    pitch_all = np.load(f"{input_folder}/pitchs.npy")
    loudness_all = np.load(f"{input_folder}/loudness.npy")

    for i in range(len(pitch_all)):
        pitch = pitch_all[i]
        loudness = loudness_all[i]

        """Обрабатывает один аудиофайл: извлекает параметры, синтезирует, сохраняет."""
        output_name = f"{i}{suffix}.wav"
        output_path = output_dir / output_name

        if skip_existing and output_path.exists():
            logging.info(f"Пропуск (уже существует): {output_path}")
            return

        # Параметры из конфига
        sampling_rate = config["preprocess"]["sampling_rate"]
        block_size = config["preprocess"]["block_size"]


        if len(pitch) == 0:
            logging.warning(f"Пустой аудиофайл: {i}")
            return

        # Предупреждение для длинных файлов
        duration = len(pitch) * block_size / sampling_rate
        if duration > 30.0:
            logging.warning(
                f"Файл {i} длинный ({duration:.1f} сек). "
                "Может потребоваться много памяти."
            )

        logging.info(f"Обработка {i} (длительность {duration:.2f} сек)")

        # # Нормализация громкости
        # mean_loudness = config["data"].get("mean_loudness", 0.0)
        # std_loudness = config["data"].get("std_loudness", 1.0)
        # if std_loudness == 0:
        #     std_loudness = 1e-8
        # loudness_normalized = (loudness - mean_loudness) / std_loudness
        loudness_normalized = loudness

        # Тензоры
        pitch = fit_pitch_for_instrument(pitch, config, instrument_id)
        pitch_tensor = torch.from_numpy(pitch).float().unsqueeze(0).unsqueeze(-1).to(device)
        loudness_tensor = (
            torch.from_numpy(loudness_normalized).float().unsqueeze(0).unsqueeze(-1).to(device)
        )

        # Инференс
        with torch.no_grad():
            try:
                class_id = torch.tensor([instrument_id], dtype=torch.long, device=device)
                output = model(pitch_tensor, loudness_tensor, class_id)
            except Exception as e:
                raise e
                logging.error(f"Ошибка инференса для {i}: {e}")
                return

        output = output.squeeze().cpu().numpy()

        # Нормализация для предотвращения клиппинга
        max_val = np.abs(output).max()
        if max_val > 1.0:
            output = output / max_val
            logging.debug(f"Нормализовано (max было {max_val:.3f}) для {i}")

        # Сохранение
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            import soundfile as sf

            sf.write(output_path, output, sampling_rate)
            logging.info(f"Сохранено: {output_path}")
        except Exception as e:
            logging.error(f"Ошибка сохранения {output_path}: {e}")

# короче, в этой модели ошибка в том, что первая по по порядку вычислений модель выводит 
# аудио, а вторая принимает на вход уже предобработанные numpy массивы - результат работы preprocess.py.
# но вот проблема: просто так из кода запустить main из preprocess.py мы не можем.
# нам нужна новая функция (или перегрузка) в preprocess.py,
# которая будет принимать массив с аудио и напрямую возвращать массивы, а не записывать их на диск.
# именно ее мы и будем вызывать в forward между моделями
class PairedModel(torch.nn.Module):
    """
    Класс, объединяющий две DDSP модели для парной обработки.
    Первая модель используется для извлечения параметров,
    вторая — для синтеза.
    """

    def __init__(self, 
                 model_1_path: torch.jit.ScriptModule, 
                 model_2_path: torch.jit.ScriptModule, 
                 device: torch.device,
                 sampling_rate,
                 block_size,
                 signal_length,
                 oneshot,
                 ):
        super().__init__()
        self.sampling_rate = sampling_rate
        self.block_size = block_size
        self.signal_length = signal_length
        self.oneshot = oneshot
        try:
            self.model_1 = load_model(model_1_path, device)
        except Exception as e:
            logging.error(f"Ошибка загрузки модели: {e}")
            sys.exit(1)
        try:
            self.model_2 = load_model(model_2_path, device)
        except Exception as e:
            logging.error(f"Ошибка загрузки модели: {e}")
            sys.exit(1)

    def forward(self, pitch, loudness):
        intermediate_output = self.model_2(pitch, loudness)

        audio_batch = intermediate_output.detach().squeeze(-1).cpu().numpy()
        _, pitches, loudnesses = preprocess_audio_batch(
            batch_audio_array=audio_batch,
            sampling_rate=self.sampling_rate,
            block_size=self.block_size,
            signal_length=self.signal_length,
            oneshot=self.oneshot,
        )

        pitch_tensor = torch.from_numpy(pitches).float().unsqueeze(-1).to(intermediate_output.device)
        loudness_tensor = torch.from_numpy(loudnesses).float().unsqueeze(-1).to(intermediate_output.device)

        return self.model_1(pitch_tensor, loudness_tensor)

    # def forward(self, pitch, loudness):
    #     # Прогоняем через вторую модель (например, для извлечения параметров)
    #     intermediate_output = self.model_2(pitch, loudness)
    #     preprocessed_output = preprocess_audio_batch(
    #         batch_audio_array=intermediate_output.cpu().numpy(),
    #         sampling_rate=self.sampling_rate,
    #         block_size=self.block_size,
    #         signal_length=self.signal_length,
    #         oneshot=self.oneshot
    #     )
    #     # Прогоняем через первую модель (например, для синтеза)
    #     final_output = self.model_1(preprocessed_output, loudness)
    #     return final_output

# добавить аргумент model_2 (к папке экспортированной модели, а не к файлу .ts) - есть 
# добавить класс, объединяющий две модели
# результирующая модель это экземпляр объединяющего класса 
# посмотреть что по данным там
# технически мы можем брать данные из файла конфига, но нам же нужны и тестовые данные
# хотя нам нужна в один момент только одна подвыборка - первой модели

def main():
    parser = argparse.ArgumentParser(
        description="Генерация аудио с помощью DDSP timbre transfer модели."
    )
    parser.add_argument(
        "--model_path_1",
        type=Path,
        required=True,
        help="Путь к папке первой экспортированной .ts модели",
    )
    # валидация замены будет происходить пока так (на примере модель 1 скрипка и модель 2 флейта):
    # берем данные модели 1 (скрипка), прогоняем через модель 2 (получаем флейту)
    # прогоняем через модель 1 (получаем скрипку) и сравниваем с исходной скрипкой
    # или наоборот (берем данные модели 2, прогоняем через модель 1, 
    # потом через модель 2 и сравниваем с исходной мелодией)

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Путь к аудиофайлу или директории с аудиофайлами",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Директория для сохранения результатов",
    )
    parser.add_argument(
                "--model_path_2",
                default=None,
                type=Path,
                help="Путь к папке второй экспортированной .ts модели (для парных метрик)",
            )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Путь к YAML конфигу (по умолчанию config.yaml)",
    )
    parser.add_argument(
        "--instrument",
        type=str,
        default=None,
        help="Класс инструмента из data.instrument_classes (например, flute или violin).",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Суффикс, добавляемый к имени выходного файла (например, '_converted')",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Устройство: 'cuda', 'cpu', или 'cuda:0'. По умолчанию автоматически.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Пропускать файлы, которые уже существуют в выходной директории",
    )
    parser.add_argument(
        "--log_file",
        type=Path,
        default=None,
        help="Путь к файлу для логирования (по умолчанию только в консоль)",
    )

    args = parser.parse_args()

    # Настройка логирования
    setup_logging(log_file=args.log_file)

    # Выбор устройства
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logging.info(f"Используется устройство: {device}")

    # Загрузка конфига
    try:
        config = load_config(args.config)
    except Exception as e:
        logging.error(f"Ошибка загрузки конфига {args.config}: {e}")
        sys.exit(1)

    instrument_classes = config.get("data", {}).get("instrument_classes", {})
    if args.instrument is None:
        instrument_id = 0
    elif args.instrument not in instrument_classes:
        raise ValueError(
            f"Unknown instrument {args.instrument!r}; "
            f"available classes: {list(instrument_classes)}"
        )
    else:
        instrument_id = instrument_classes[args.instrument]

    # Загрузка модели
    try:
        if args.model_path_2 is None:
            model = load_model(args.model_path_1, device)
        else:
            model = PairedModel(
                args.model_path_1,
                args.model_path_2,
                device,
                sampling_rate=config["preprocess"]["sampling_rate"],
                block_size=config["preprocess"]["block_size"],
                signal_length=config["preprocess"]["signal_length"],
                oneshot=config["preprocess"]["oneshot"],
            )
    except Exception as e:
        logging.error(f"Ошибка загрузки модели: {e}")
        sys.exit(1)

    # # Сбор списка файлов
    # try:
    #     audio_files = collect_audio_files(args.input)
    # except Exception as e:
    #     logging.error(str(e))
    #     sys.exit(1)

    # if not audio_files:
    #     logging.warning("Нет аудиофайлов для обработки")
    #     sys.exit(0)

    # Создание выходной директории
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Счётчики для сводки
    success_count = 0
    error_count = 0
    skip_count = 0

    # Обработка каждого файла
    preprocessed_input_folder = args.input
    try:
        process_preprocessed(
            input_folder=preprocessed_input_folder,
            output_dir=args.output_dir,
            model=model,
            config=config,
            device=device,
            suffix=args.suffix,
            skip_existing=args.skip_existing,
            instrument_id=instrument_id,
        )
        success_count += 1
    except Exception as e:
        raise e
        # process_file уже логирует ошибки, но на всякий случай
        logging.error(f"Необработанная ошибка: {e}")
        error_count += 1
        raise e

    # # Обработка каждого файла
    # for audio_file in audio_files:
    #     if args.skip_existing and (args.output_dir / f"{audio_file.stem}{args.suffix}.wav").exists():
    #         skip_count += 1
    #         continue
    #     try:
    #         process_file(
    #             input_audio_path=audio_file,
    #             output_dir=args.output_dir,
    #             model=model,
    #             config=config,
    #             device=device,
    #             suffix=args.suffix,
    #             skip_existing=args.skip_existing,
    #         )
    #         success_count += 1
    #     except Exception as e:
    #         # process_file уже логирует ошибки, но на всякий случай
    #         logging.error(f"Необработанная ошибка для {audio_file}: {e}")
    #         error_count += 1

    logging.info(
        f"Генерация завершена. Успешно: {success_count}, "
        f"пропущено: {skip_count}, ошибок: {error_count}"
    )


if __name__ == "__main__":
    main()