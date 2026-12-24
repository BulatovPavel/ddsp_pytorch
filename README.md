# Differentiable Digital Signal Processing

![ddsp_tilde_screenshot](patchs/screenshot_bitwig.png)

Implementation of the [DDSP model](https://github.com/magenta/ddsp) using PyTorch. This implementation can be exported to a torchscript model, ready to be used inside a realtime environment (see [this video](https://www.youtube.com/watch?v=_U6Bn-1FDHc)).

## Pretrained models

| instrument | realtime | preprocessing | sampling rate |                                  link                                  |
| :--------: | :------: | :-----------: | :-----------: | :--------------------------------------------------------------------: |
| saxophone  |   true   |  `sigmund~`   |     48kHz     | [download](https://nubo.ircam.fr/index.php/s/7AenL27BEaxLkKi/download) |
|   violin   |   true   |  `sigmund~`   |     48kHz     | [download](https://nubo.ircam.fr/index.php/s/f6XB4Kp9onxiNwZ/download) |
<!-- |   violin   |   true   |    `crepe`    |     48kHz     | [download](https://nubo.ircam.fr/index.php/s/LzTsYr8zdqHYdMy/download) | -->
<!-- |   violin   |  false   |    `crepe`    |     48kHz     | [download](https://nubo.ircam.fr/index.php/s/LMFo3eAb3C5by23/download) | -->


## Usage

Edit the `config.yaml` file to fit your needs (audio location, preprocess folder, sampling rate, model parameters...), then preprocess your data using 

```bash
python preprocess.py
```

You can then train your model using 

```bash
python train.py --name mytraining --steps 10000000 --batch 16 --lr .001
```

Once trained, export it using

```bash
python export.py --run runs/mytraining/
```

### Training with instrument conditioning

The multi-instrument setup uses `data.training_sources` and
`data.instrument_classes` in `config.yaml`. Each source points to a preprocessed
folder containing `signals.npy`, `pitchs.npy`, and `loudness.npy`; its `instrument`
value selects the categorical class ID. The default configuration uses the
preprocessed flute and violin datasets and initializes model weights from the
flute checkpoint:

```bash
python train.py --name urmp_flute_violin --steps 500000
```

Override the starting checkpoint with `--resume <state.pth>`. To avoid writing
evaluation WAV files during long runs, pass `--save-eval-audio false`. The exported
TorchScript model accepts an optional third input, `instrument_id` (a scalar or
one ID per batch item); if omitted, class ID `0` is used. For `src/generate.py`,
select a named class with `--instrument flute` or `--instrument violin`.
`--steps` is the maximum number of optimizer updates, and `--batch` is the
per-process batch size (so DDP on two GPUs has twice that effective batch size).

For timbre transfer, `data.instrument_pitch_ranges` optionally sets playable
MIDI ranges for target instruments. The configured flute range is C4-C7
(`[60, 96]`) and violin range is G3-E7 (`[55, 100]`). The contour is first
shifted by whole octaves toward the range center, then any remaining
out-of-range notes are folded by octaves. Pitch class is preserved, and
temporal hysteresis avoids octave flips during vibrato. Add an instrument name
and its `[min_midi, max_midi]` pair to this mapping to support more instruments.
Instruments without a range entry retain the original pitch.

### Generate and evaluate transfer in both directions

For one exported multi-instrument model, `src/evaluate_transfer.py` replaces the
generation and unpaired-evaluation steps in one run. It generates A→B and B→A
from two input folders, then compares each direction with its separately
specified real target-reference folder. Generated WAVs keep the original file
stems and relative subfolders; each output folder gets a `metrics.json` with
FAD and KID.

```powershell
python src\evaluate_transfer.py `
  --model-dir "exported\export_urmp30_violin_flute_adain_60k_steps" `
  --input-a-dir "data\test\flute" `
  --input-b-dir "data\test\violin" `
  --reference-a-dir "data\reference\flute" `
  --reference-b-dir "data\reference\violin" `
  --class-a flute `
  --class-b violin `
  --output-a-to-b "outputs\flute_to_violin" `
  --output-b-to-a "outputs\violin_to_flute"
```

The export folder must contain exactly one `*_pretrained.ts`; its config is
detected automatically unless `--config` is supplied. The config must define
both class labels in `data.instrument_classes`. `--reference-a-dir` is used only
for B→A, and `--reference-b-dir` only for A→B. Use `--overwrite` to replace
output WAVs with matching names. The embedding model, window length, hop length,
and batch size default to the export config's `eval` section (or VGGish, 1.0 s,
0.5 s, and 32 if unset); override them with `--emb-model`, `--window-len`,
`--hop-len`, and `--batch-size`.

### Kaggle with Python 3.10

Kaggle's notebook kernel and a separately created environment are different
interpreters. To keep the notebook kernel unchanged and run training under
Python 3.10, enable Internet and GPU in the notebook settings, then create a
Linux environment with micromamba:

```bash
mkdir -p /tmp/micromamba-bin
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
  | tar -xvj -C /tmp/micromamba-bin bin/micromamba
/tmp/micromamba-bin/bin/micromamba create -y \
  -r /tmp/mamba-root -p /tmp/ddsp-py310 -c conda-forge python=3.10 pip
```
``` python
!mkdir -p /tmp/micromamba-bin
!curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /tmp/micromamba-bin bin/micromamba
!/tmp/micromamba-bin/bin/micromamba create -y -r /tmp/mamba-root -p /tmp/ddsp-py310 -c conda-forge python=3.10 pip
```

Install a CUDA-enabled PyTorch build and the training dependencies into that
environment:

```bash
/tmp/ddsp-py310/bin/python -m pip install torch==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
/tmp/ddsp-py310/bin/python -m pip install \
  numpy==1.26.4 librosa scipy einops tqdm effortless_config \
  soundfile pyyaml tensorboard
```

Before training, verify that this interpreter sees the Kaggle GPU:

```bash
/tmp/ddsp-py310/bin/python -c \
  "import sys, torch; print(sys.version); print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()"
```

Attach the preprocessed datasets and the flute `state.pth` as Kaggle Inputs.
Set the `training_sources` paths in `kaggle_config.yaml` to their actual
`/kaggle/input/...` mount paths, then launch training using the Python 3.10
interpreter (not the notebook's default `python`). For two Kaggle GPUs, select
the `T4 x2` accelerator and use `torchrun`; `--batch` is the batch size per GPU,
so use 8 to keep an effective batch size of 16:

```bash
/tmp/ddsp-py310/bin/torchrun --standalone --nproc_per_node=2 \
  /kaggle/working/ddsp_pytorch/train.py \
  --config kaggle_config.yaml \
  --name urmp_flute_violin \
  --root /kaggle/working/runs \
  --steps 500000 --batch 8 \
  --resume /kaggle/input/<checkpoint-dataset>/state.pth \
  --save-eval-audio false
```

For one GPU, run the script with the normal Python 3.10 executable instead of
`torchrun`. The trainer shards data across processes and writes logs/checkpoints
only from rank 0. It exits with an error if more GPU processes are requested
than CUDA devices available.

The Python environment lives under `/tmp` so it is not included in Kaggle
Outputs. The run and its checkpoint are written under `/kaggle/working/runs`;
evaluation WAV files are disabled.

It will produce a file named `ddsp_pretrained_mytraining.ts`, that you can use inside a python environment like that

```python
import torch

model = torch.jit.load("ddsp_pretrained_mytraining.ts")

pitch = torch.randn(1, 200, 1)
loudness = torch.randn(1, 200, 1)

audio = model(pitch, loudness)
```

## Realtime usage

**Be sure that the `block_size` defined in `config.yaml` is a power of 2 if you want to use the model in realtime!**

If you want to use DDSP in realtime (yeah), we provide a pure data external wrapping everything. Export your trained model using

```bash
python export.py --run runs/mytraining/ --realtime true
```

This will disable the reverb and enable the use of the model in realtime. For now the external works on CPU, but you can enable GPU accelerated inference by changing `realtime/ddsp_tilde/ddsp_model.h` `DEVICE` to `torch::kCUDA`. Inside Pd, simply send `load your_model.ts` to the `ddsp~` object. The first inlet must be a pitch signal, the second a loudness signal. It can be directly plugged to the `sigmund~` object for real-time timbre transfer.

You can then apply the exported impulse response using a convolution reverb (such as `partconv~` from the `bsaylor` library).

## Compilation

You will need `cmake`, a C++ compiler, and `libtorch` somewhere on your computer. Then, run

```bash
cd realtime
mkdir build
cd build
cmake ../ -DCMAKE_PREFIX_PATH=/path/to/libtorch -DCMAKE_BUILD_TYPE=Release
make install
```

If you already have `pytorch` installed via pip inside a virtual environment, you can use the following `PREFIX_PATH`:

```bash
cmake ../ -DCMAKE_PREFIX_PATH=~/miniconda3/lib/python3.X/site-packages/torch -DCMAKE_BUILD_TYPE=Release
make install
```

By default, it will install the external in `~/Documents/Pd/externals`. 
