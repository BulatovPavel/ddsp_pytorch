import shutil
import os
import argparse

import os
import soundfile as sf
import numpy as np

def split_and_pad_audio(input_file, output_dir, chunk_duration_sec=30):
    # 1. Читаем аудиофайл целиком
    # data — матрица (семплы, каналы) или вектор (семплы) для моно
    data, samplerate = sf.read(input_file)
    
    # Считаем, сколько семплов в одном 30-секундном куске
    chunk_samples = chunk_duration_sec * samplerate
    total_samples = len(data)
    
    # Создаем папку для результатов, если её нет
    os.makedirs(output_dir, exist_ok=True)
    
    base_name = os.path.splitext(os.path.basename(input_file))[0]
    
    # Запускаем цикл нарезки
    start = 0
    chunk_idx = 0
    
    while start < total_samples:
        end = start + chunk_samples
        
        # 2. Нарезаем по времени
        chunk_data = data[start:end]
        
        # 3. Если это последний кусок и он короче 30 секунд — паддим пустотой
        if len(chunk_data) < chunk_samples:
            # Вычисляем, сколько семплов тишины не хватает
            missing_samples = chunk_samples - len(chunk_data)
            
            # Проверяем размерность (моно или стерео), чтобы создать правильную тишину
            if chunk_data.ndim > 1:
                # Стерео / Мультиканал: добавляем нули по форме (missing_samples, каналы)
                num_channels = chunk_data.shape[1]
                padding = np.zeros((missing_samples, num_channels), dtype=chunk_data.dtype)
            else:
                # Моно: просто вектор нулей
                padding = np.zeros(missing_samples, dtype=chunk_data.dtype)
            
            # Соединяем кусок аудио с тишиной
            chunk_data = np.concatenate((chunk_data, padding), axis=0)
            
        # Формируем имя для нового файла
        output_file = os.path.join(output_dir, f"{base_name}_chunk_{chunk_idx:03d}.wav")
        
        # 4. Записываем нарезанную дорожку
        sf.write(output_file, chunk_data, samplerate)
        
        # Сдвигаем указатель на следующий шаг
        start = end
        chunk_idx += 1

# Пример использования:
# split_and_pad_audio("my_track.wav", "output_chunks")


parser = argparse.ArgumentParser(description='Prepare URM dataset')
parser.add_argument('--inpath', default="E:/Datasets/URMP", type=str, required=True, help='Path to the input URM dataset directory')
parser.add_argument('--outpath', default="E:/Datasets/urmp_ddsp", type=str, required=True, help='Path to the output prepared dataset directory')

args = parser.parse_args()
inpath, outpath = args.inpath, args.outpath

# 1) Скопировать все подходящие wav файлы в подходящие директории
# btw
# Структура папок в outpath будет следующей:
# outpath/
#   instrument_name_1/
#       AuSep_i_instrument_name_i_part_j.wav
#   instrument_name_2/
#       AuSep_i_instrument_name_i_part_j.wav
#   ...
# 
# 2) Все вавки должны быть одинаковой длины (обрезка или паддинг)
# 
# имена инструментов в URMP dataset
urmp_instruments = {
    "vn": "violin",
    "vc": "cello",
    "fl": "flute",
    "cl": "clarinet",
    "tpt": "trumpet",
    "sax": "saxophone",
    "va": "viola",
    "ob": "oboe",
    "bn": "bassoon",
    "hn": "horn",
    "tbn": "trombone",
    "tba": "tuba",
    "db": "double bass"
}

# создаем выходную папку
# os.makedirs(outpath, exist_ok=True)

# получаем список директорий из urmp, каждая из которых - отдельный микс
dirs = [inpath + "/" + f.name for f in os.scandir(inpath) if not f.name.startswith(".")]
# итерация по миксам
for dir in dirs:
    # получение списка сепарированных мелодий
    melodies = [f for f in os.listdir(dir) if f.startswith("AuSep")]
    # итерация по сепарированным мелодиям в папке (по отдельным дорожкам)
    for melody in melodies:
        instrument = urmp_instruments[melody.split("_")[2]]
        output_dir = outpath + "/" + instrument

        split_and_pad_audio(dir + "/" + melody, output_dir, 30)

        # # читаем файл

        # # обрезаем файл

        # # применяем паддинг к последнему файлу

        # # записываем файлы в папку назначения
        # os.makedirs(output_dir, exist_ok=True)
        # shutil.copyfile(dir + "/" + melody, output_dir + "/" + melody)

        