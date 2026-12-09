import yaml
import pathlib
import librosa as li
from ddsp.core import extract_loudness, extract_pitch
from effortless_config import Config
import numpy as np
from tqdm import tqdm
import numpy as np
from os import makedirs, path
import torch
from scipy.io import wavfile


def get_files(data_location, extension, **kwargs):
    return list(pathlib.Path(data_location).rglob(f"*.{extension}"))

# может сюда добавить аргумент-флаг, о том, является ли f файлом или массивом,
# и если массив, то сразу возвращать массивы, а не записывать на диск
def preprocess(f, sampling_rate, block_size, signal_length, oneshot, is_array=False, **kwargs):
    if is_array:
        x = f
        sr = sampling_rate
    else:
        x, sr = li.load(f, sr=sampling_rate)
    N = (signal_length - len(x) % signal_length) % signal_length
    x = np.pad(x, (0, N))

    if oneshot:
        x = x[..., :signal_length]

    pitch = extract_pitch(x, sampling_rate, block_size)
    loudness = extract_loudness(x, sampling_rate, block_size)

    x = x.reshape(-1, signal_length)
    pitch = pitch.reshape(x.shape[0], -1)
    loudness = loudness.reshape(x.shape[0], -1)

    return x, pitch, loudness


class Dataset(torch.utils.data.Dataset):
    def __init__(self, out_dir):
        super().__init__()
        self.signals = np.load(path.join(out_dir, "signals.npy"))
        self.pitchs = np.load(path.join(out_dir, "pitchs.npy"))
        self.loudness = np.load(path.join(out_dir, "loudness.npy"))

    def __len__(self):
        return self.signals.shape[0]

    def __getitem__(self, idx):
        s = torch.from_numpy(self.signals[idx])
        p = torch.from_numpy(self.pitchs[idx])
        l = torch.from_numpy(self.loudness[idx])
        return s, p, l


class MultiInstrumentDataset(torch.utils.data.Dataset):
    def __init__(self, sources, instrument_classes):
        super().__init__()
        if not sources:
            raise ValueError("data.training_sources must contain at least one source.")

        class_ids = list(instrument_classes.values())
        if sorted(class_ids) != list(range(len(class_ids))):
            raise ValueError(
                "data.instrument_classes IDs must be unique consecutive integers "
                "starting at 0."
            )

        self.sources = []
        self.cumulative_sizes = []
        total_size = 0

        for source in sources:
            instrument = source["instrument"]
            if instrument not in instrument_classes:
                raise ValueError(
                    f"Instrument {instrument!r} is missing from "
                    "data.instrument_classes."
                )

            source_dir = source["path"]
            signals = np.load(path.join(source_dir, "signals.npy"))
            pitchs = np.load(path.join(source_dir, "pitchs.npy"))
            loudness = np.load(path.join(source_dir, "loudness.npy"))

            if signals.shape[0] != pitchs.shape[0] or signals.shape[0] != loudness.shape[0]:
                raise ValueError(
                    f"Sample counts differ in preprocessed source {source_dir!r}."
                )
            if pitchs.shape != loudness.shape:
                raise ValueError(
                    f"Pitch and loudness shapes differ in preprocessed source {source_dir!r}."
                )

            self.sources.append((
                signals,
                pitchs,
                loudness,
                instrument_classes[instrument],
            ))
            total_size += signals.shape[0]
            self.cumulative_sizes.append(total_size)

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError("Dataset index out of range.")

        previous_size = 0
        for cumulative_size, source in zip(self.cumulative_sizes, self.sources):
            if idx < cumulative_size:
                local_idx = idx - previous_size
                signals, pitchs, loudness, instrument_id = source
                return (
                    torch.from_numpy(signals[local_idx]),
                    torch.from_numpy(pitchs[local_idx]),
                    torch.from_numpy(loudness[local_idx]),
                    torch.tensor(instrument_id, dtype=torch.long),
                )
            previous_size = cumulative_size

        raise IndexError("Dataset index out of range.")


# под этот флаг нужно все теперь менять, перекраивать на случай если он будет false
# либо нужно будет сделать отдельную функцию, которая будет принимать массив с аудио 
# и возвращать массивы, а не записывать на диск
def main(save=True):
    class args(Config):
        CONFIG = "config.yaml"

    args.parse_args()
    with open(args.CONFIG, "r") as config:
        config = yaml.safe_load(config)

    files = get_files(**config["data"])
    pb = tqdm(files)

    signals = []
    pitchs = []
    loudness = []

    for f in pb:
        pb.set_description(str(f))
        x, p, l = preprocess(f, **config["preprocess"])
        signals.append(x)
        pitchs.append(p)
        loudness.append(l)
    # for f in pb:
    #     try:
    #         pb.set_description(str(f))
    #         x, p, l = preprocess(f, **config["preprocess"])
    #         signals.append(x)
    #         pitchs.append(p)
    #         loudness.append(l)
    #     except Exception as e:
    #         print(f"\nERROR in {f}: {e}")  # Показать ошибку
    #         continue

    signals = np.concatenate(signals, 0).astype(np.float32)
    pitchs = np.concatenate(pitchs, 0).astype(np.float32)
    loudness = np.concatenate(loudness, 0).astype(np.float32)

    out_dir = config["preprocess"]["out_dir"]
    
    makedirs(out_dir, exist_ok=True)

    np.save(path.join(out_dir, "signals.npy"), signals)
    np.save(path.join(out_dir, "pitchs.npy"), pitchs)
    np.save(path.join(out_dir, "loudness.npy"), loudness)

# TODO по уму нужно main сделать только точкой входа и чтобы она пользовалась этой функцией
def preprocess_audio_batch(batch_audio_array, sampling_rate, block_size, signal_length, oneshot):
    files = batch_audio_array
    pb = tqdm(files)

    signals = []
    pitchs = []
    loudness = []

    # sampling_rate: &samplingrate 48000
    # signal_length: &signallength 1440000 # 16 секунд на 48kHz (48000 * 16 + остаток для кратности block_size)
    # block_size: &blocksize 128 # must be a power of 2 if using realtime

    # oneshot: true # crop every audio file to exactly signal length
    # out_dir: ./preprocessed/urmp/flute30_wsl/

    for f in pb:
        pb.set_description(str(f))
        x, p, l = preprocess(f,
                             sampling_rate=sampling_rate,
                             block_size=block_size,
                             signal_length=signal_length,
                             oneshot=oneshot,
                             is_array=True,
        )
        signals.append(x)
        pitchs.append(p)
        loudness.append(l)
    # for f in pb:
    #     try:
    #         pb.set_description(str(f))
    #         x, p, l = preprocess(f, **config["preprocess"])
    #         signals.append(x)
    #         pitchs.append(p)
    #         loudness.append(l)
    #     except Exception as e:
    #         print(f"\nERROR in {f}: {e}")  # Показать ошибку
    #         continue

    signals = np.concatenate(signals, 0).astype(np.float32)
    pitchs = np.concatenate(pitchs, 0).astype(np.float32)
    loudness = np.concatenate(loudness, 0).astype(np.float32)

    return signals, pitchs, loudness

# def main():
#     class args(Config):
#         CONFIG = "config.yaml"

#     args.parse_args()
#     with open(args.CONFIG, "r") as config:
#         config = yaml.safe_load(config)

#     print(f"Data location: {config['data']['data_location']}")  # Отладка 1
#     print(f"Extension: {config['data']['extension']}")  # Отладка 2
    
#     files = get_files(**config["data"])
#     print(f"Found {len(files)} files")  # Отладка 3
    
#     if not files:
#         print("ERROR: No files found!")
#         return
    
#     for f in files[:3]:  # Показать первые 3
#         print(f"  - {f}")
    
#     pb = tqdm(files)

#     signals = []
#     pitchs = []
#     loudness = []

#     for f in pb:
#         try:
#             pb.set_description(str(f))
#             x, p, l = preprocess(f, **config["preprocess"])
#             signals.append(x)
#             pitchs.append(p)
#             loudness.append(l)
#         except Exception as e:
#             print(f"\nERROR in {f}: {e}")
#             continue

#     print(f"Processed {len(signals)} files")  # Отладка 4
    
#     if not signals:
#         print("ERROR: No signals processed!")
#         return

#     signals = np.concatenate(signals, 0).astype(np.float32)
#     pitchs = np.concatenate(pitchs, 0).astype(np.float32)
#     loudness = np.concatenate(loudness, 0).astype(np.float32)

#     out_dir = config["preprocess"]["out_dir"]
#     makedirs(out_dir, exist_ok=True)

#     np.save(path.join(out_dir, "signals.npy"), signals)
#     np.save(path.join(out_dir, "pitchs.npy"), pitchs)
#     np.save(path.join(out_dir, "loudness.npy"), loudness)
#     print("Done!")


if __name__ == "__main__":
    main()