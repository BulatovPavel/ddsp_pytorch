#!/usr/bin/env python3
"""
evaluate.py — вычисление объективных метрик для оценки переноса тембра.

Использует модули:
  - data_utils (загрузка, нарезка)
  - embeddings (извлечение эмбеддингов)
  - metrics.distribution_metrics (FAD, KID)
  - metrics.spectral_metrics (LSD, MCD)
  - metrics.classifier_metrics (опционально, пока не реализовано)

Пример запуска:
    python src/evaluate.py \
        --generated_dir outputs/eval/run_001/generated_audio \
        --reference_target data/raw/bach10/flute \
        --reference_source data/raw/bach10/violin \
        --config configs/config.yaml \
        --output_json outputs/eval/run_001/metrics.json \
        --emb_model panns \
        --paired
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np
import torch

from metrics.distribution_metrics import compute_fad

# Настройка путей, чтобы импортировать наши модули
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data_utils import load_audio, collect_audio_files, split_into_windows, setup_logging
from src.embeddings import EmbeddingExtractor
# from src.metrics.distribution_metrics import compute_fad, compute_kid
from src.metrics.spectral_metrics import compute_lsd, compute_mcd
from src.metrics.pitch_metrics import compute_pitch_metrics_from_dir
# from src.metrics.classifier_metrics import TimbreClassifier  # пока не реализовано

def load_config(config_path: Path) -> dict:
    """Загружает YAML-конфиг."""
    import yaml
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def extract_embeddings_for_files(
    file_list: List[Path],
    extractor: EmbeddingExtractor,
    sr: int,
    win_len: float,
    hop_len: float,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Для списка файлов загружает аудио, нарезает на окна и извлекает эмбеддинги.
    Возвращает объединённый массив эмбеддингов (N, D).
    """
    all_embs = []
    for file_path in file_list:
        audio = load_audio(file_path, sr=sr)
        if len(audio) == 0:
            continue
        windows = split_into_windows(audio, sr, win_len, hop_len)
        if not windows:
            continue
        embs = extractor.extract_windows(windows, sr, batch_size=batch_size)
        if embs.size > 0:
            all_embs.append(embs)
    if all_embs:
        return np.vstack(all_embs)
    else:
        return np.array([])

def compute_paired_spectral_metrics(
    gen_dir: Path,
    ref_target_dir: Path,
    sr: int,
) -> Dict[str, float]:
    """
    Ищет файлы с одинаковыми stem в gen_dir и ref_target_dir,
    загружает их и считает LSD и MCD. Возвращает средние значения.
    """
    gen_files = {f.stem: f for f in collect_audio_files(gen_dir)}
    ref_files = {f.stem: f for f in collect_audio_files(ref_target_dir)}
    common_stems = set(gen_files.keys()) & set(ref_files.keys())
    if not common_stems:
        logging.warning("Нет файлов с одинаковыми именами для парных метрик.")
        return {}

    lsd_values = []
    mcd_values = []
    for stem in sorted(common_stems):
        try:
            audio_gen = load_audio(gen_files[stem], sr=sr)
            audio_ref = load_audio(ref_files[stem], sr=sr)
            # Приводим к одинаковой длине (min)
            min_len = min(len(audio_gen), len(audio_ref))
            audio_gen = audio_gen[:min_len]
            audio_ref = audio_ref[:min_len]
            lsd_values.append(compute_lsd(audio_ref, audio_gen, sr))
            mcd_values.append(compute_mcd(audio_ref, audio_gen, sr))
        except Exception as e:
            logging.error(f"Ошибка при вычислении парных метрик для {stem}: {e}")
    if not lsd_values:
        return {}

    return {
        "LSD_mean": float(np.mean(lsd_values)),
        "LSD_std": float(np.std(lsd_values)),
        "MCD_mean": float(np.mean(mcd_values)),
        "MCD_std": float(np.std(mcd_values)),
    }

def main():
    parser = argparse.ArgumentParser(description="Оценка переноса тембра с помощью FAD/KID и парных метрик.")
    parser.add_argument('--generated_dir', type=Path, required=True,
                        help='Папка со сгенерированными аудио.')
    parser.add_argument('--reference_target', type=Path, required=True,
                        help='Папка или файл с реальными записями целевого инструмента.')
    parser.add_argument('--reference_source', type=Path, default=None,
                        help='Папка или файл с реальными записями исходного инструмента (для baseline).')
    parser.add_argument('--config', type=Path, default=Path('configs/config.yaml'),
                        help='Путь к YAML конфигу.')
    parser.add_argument('--output_json', type=Path, required=True,
                        help='Куда сохранить результаты (JSON).')
    parser.add_argument('--emb_model', type=str, default='vggish',
                        choices=['panns', 'vggish', 'spice'],
                        help='Модель для эмбеддингов.')
    parser.add_argument('--classifier_model', type=Path, default=None,
                        help='Путь к обученному классификатору (пока не реализовано).')
    parser.add_argument('--paired', action='store_true',
                        help='Вычислять парные LSD/MCD для файлов с одинаковыми именами.')
    parser.add_argument('--device', type=str, default=None,
                        help='Устройство: cuda, cpu, cuda:0.')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Размер батча для извлечения эмбеддингов.')
    args = parser.parse_args()

    # if not args.reference_target:
    #     args.reference_target = Path(config['eval'].get('reference_target'))
    # if not args.reference_source:
    #     args.reference_source = Path(config['eval'].get('reference_source'))

    # Логирование
    setup_logging()
    logger = logging.getLogger(__name__)

    # Устройство
    if args.device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    logger.info(f'Используется устройство: {device}')

    # Загружаем конфиг
    config = load_config(args.config)
    sr = config['preprocess']['sampling_rate']
    win_len = config.get('eval', {}).get('window_len', 1.0)
    hop_len = config.get('eval', {}).get('hop_len', 0.5)

    # Собираем списки файлов
    gen_files = collect_audio_files(args.generated_dir)
    ref_target_files = collect_audio_files(args.reference_target)
    if not gen_files or not ref_target_files:
        logger.error('Не найдены аудиофайлы в указанных папках.')
        sys.exit(1)
    logger.info(f'Сгенерированных файлов: {len(gen_files)}, референсных (target): {len(ref_target_files)}')

    # Создаём экстрактор
    extractor = EmbeddingExtractor(args.emb_model, device)

    # Извлекаем эмбеддинги
    logger.info('Извлечение эмбеддингов для референса целевого инструмента...')
    emb_target = extract_embeddings_for_files(
        ref_target_files, extractor, sr, win_len, hop_len, args.batch_size
    )
    logger.info(f'Получено {emb_target.shape[0]} эмбеддингов для target.')

    logger.info('Извлечение эмбеддингов для сгенерированных аудио...')
    emb_gen = extract_embeddings_for_files(
        gen_files, extractor, sr, win_len, hop_len, args.batch_size
    )
    logger.info(f'Получено {emb_gen.shape[0]} эмбеддингов для generated.')

    if emb_target.size == 0 or emb_gen.size == 0:
        logger.error('Не удалось извлечь эмбеддинги.')
        sys.exit(1)

    # Вычисляем основные метрики
    metrics = {}
    logger.info('Вычисление FAD...')
    metrics['FAD_gen_target'] = compute_fad(emb_target, emb_gen)
    # logger.info('Вычисление KID...')
    # metrics['KID_gen_target'] = compute_kid(emb_target, emb_gen)

    # # Если есть референс исходного инструмента
    # if args.reference_source:
    #     ref_source_files = collect_audio_files(args.reference_source)
    #     if ref_source_files:
    #         logger.info('Извлечение эмбеддингов для baseline (source)...')
    #         emb_source = extract_embeddings_for_files(
    #             ref_source_files, extractor, sr, win_len, hop_len, args.batch_size
    #         )
    #         logger.info(f'Получено {emb_source.shape[0]} эмбеддингов для source.')
    #         if emb_source.size > 0:
    #             metrics['FAD_source_target'] = compute_fad(emb_target, emb_source)
    #             metrics['KID_source_target'] = compute_kid(emb_target, emb_source)
    #             metrics['FAD_gen_source'] = compute_fad(emb_source, emb_gen)
    #             metrics['KID_gen_source'] = compute_kid(emb_source, emb_gen)
    #         else:
    #             logger.warning('Не удалось извлечь эмбеддинги для baseline.')

    # Парные спектральные метрики
    if args.paired:
        logger.info('Вычисление парных спектральных метрик (LSD, MCD)...')
        paired_metrics = compute_paired_spectral_metrics(
            gen_dir=args.generated_dir,
            ref_target_dir=args.reference_target,
            sr=sr,
        )
        metrics.update(paired_metrics)
        # # Вычисляем метрики тональности
        # logger.info('Вычисление метрик тональности (MAE, точность, корреляция)...')
        # pitch_metrics = compute_pitch_metrics_from_dir(
        #     gen_dir=args.generated_dir,
        #     ref_dir=args.reference_source,
        #     sr=sr
        # )
        # metrics.update(pitch_metrics)

    # # Классификатор (закомментировано, так как не реализовано)
    # if args.classifier_model:
    #     logger.warning('Классификатор пока не реализован, пропускаем.')
    #     # Здесь будет код, когда TimbreClassifier будет готов
    #     # classifier = TimbreClassifier(args.classifier_model, device)
    #     # ...

    # Сохраняем результаты
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)
    logger.info(f'Результаты сохранены в {args.output_json}')

if __name__ == '__main__':
    main()