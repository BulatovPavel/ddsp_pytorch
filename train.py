import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
import yaml
from ddsp.model import DDSP
from effortless_config import Config
from os import path
from preprocess import MultiInstrumentDataset
from tqdm import tqdm
from ddsp.core import multiscale_fft, safe_log, mean_std_loudness
import soundfile as sf
from einops import rearrange
from ddsp.utils import get_scheduler
import numpy as np


class args(Config):
    CONFIG = "config.yaml"
    NAME = "debug"
    ROOT = "runs"
    STEPS = 500000
    BATCH = 16
    START_LR = 1e-3
    STOP_LR = 1e-4
    DECAY_OVER = 400000
    RESUME = "runs_urmp_flute_30/flute_urmp_30/state.pth"
    SAVE_EVAL_AUDIO = True


args.parse_args()

world_size = int(os.environ.get("WORLD_SIZE", "1"))
distributed = world_size > 1
local_rank = int(os.environ.get("LOCAL_RANK", "0"))
cuda_device_count = torch.cuda.device_count()
cuda_available = torch.cuda.is_available() and cuda_device_count > 0

if cuda_available:
    if distributed and world_size > cuda_device_count:
        raise RuntimeError(
            f"Requested {world_size} processes, but only "
            f"{cuda_device_count} CUDA device(s) are available."
        )
    if local_rank >= cuda_device_count:
        raise RuntimeError(
            f"LOCAL_RANK={local_rank}, but only "
            f"{cuda_device_count} CUDA device(s) are available."
        )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    backend = "nccl"
else:
    device = torch.device("cpu")
    backend = "gloo"

if distributed:
    dist.init_process_group(backend=backend, init_method="env://")

rank = dist.get_rank() if distributed else 0
is_main_process = rank == 0

with open(args.CONFIG, "r") as config:
    config = yaml.safe_load(config)

instrument_classes = config["data"]["instrument_classes"]
config["model"]["n_instruments"] = len(instrument_classes)
model = DDSP(**config["model"]).to(device)

dataset = MultiInstrumentDataset(
    config["data"]["training_sources"],
    instrument_classes,
)

stats_loader = DataLoader(
    dataset,
    args.BATCH,
    shuffle=False,
)
mean_loudness, std_loudness = mean_std_loudness(stats_loader)
config["data"]["mean_loudness"] = mean_loudness
config["data"]["std_loudness"] = std_loudness
config["train"]["resume_from"] = args.RESUME

if args.RESUME:
    if not path.isfile(args.RESUME):
        raise FileNotFoundError(f"Checkpoint not found: {args.RESUME}")
    pretrained = torch.load(args.RESUME, map_location="cpu")
    state = model.state_dict()
    state.update(pretrained)
    model.load_state_dict(state)

sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
dataloader = DataLoader(
    dataset,
    args.BATCH,
    shuffle=sampler is None,
    sampler=sampler,
    drop_last=True,
)

if distributed:
    model = DistributedDataParallel(
        model,
        device_ids=[local_rank] if device.type == "cuda" else None,
        output_device=local_rank if device.type == "cuda" else None,
    )

if is_main_process:
    writer = SummaryWriter(path.join(args.ROOT, args.NAME), flush_secs=20)
    with open(path.join(args.ROOT, args.NAME, "config.yaml"), "w") as out_config:
        yaml.safe_dump(config, out_config)

if distributed:
    dist.barrier()

opt = torch.optim.Adam(model.parameters(), lr=args.START_LR)

schedule = get_scheduler(
    len(dataloader),
    args.START_LR,
    args.STOP_LR,
    args.DECAY_OVER,
)

# scheduler = torch.optim.lr_scheduler.LambdaLR(opt, schedule)

best_loss = float("inf")
mean_loss = 0
n_element = 0
step = 0
epochs = int(np.ceil(args.STEPS / len(dataloader)))

for e in tqdm(range(epochs), disable=not is_main_process):
    if sampler is not None:
        sampler.set_epoch(e)

    for s, p, l, instrument_id in dataloader:
        
        s = s.to(device)
        p = p.unsqueeze(-1).to(device)
        l = l.unsqueeze(-1).to(device)

        l = (l - mean_loudness) / std_loudness

        # print(f"Shapes of s: {s.shape}, p: {p.shape}, l: {l.shape}")

        instrument_id = instrument_id.to(device)
        y = model(p, l, instrument_id).squeeze(-1)
        # print(f"Shape of y: {y.shape}")

        ori_stft = multiscale_fft(
            s,
            config["train"]["scales"],
            config["train"]["overlap"],
        )
        # print(f"Shape of ori_stft: {[stft.shape for stft in ori_stft]}")
        rec_stft = multiscale_fft(
            y,
            config["train"]["scales"],
            config["train"]["overlap"],
        )
        # print(f"Shape of rec_stft: {[stft.shape for stft in rec_stft]}")

        loss = 0
        for s_x, s_y in zip(ori_stft, rec_stft):
            lin_loss = (s_x - s_y).abs().mean()
            log_loss = (safe_log(s_x) - safe_log(s_y)).abs().mean()
            loss = loss + lin_loss + log_loss

        opt.zero_grad()
        loss.backward()
        opt.step()

        if is_main_process:
            writer.add_scalar("loss", loss.item(), step)

        step += 1

        n_element += 1
        mean_loss += (loss.item() - mean_loss) / n_element

        if step >= args.STEPS:
            break

    if not e % 10:
        loss_stats = torch.tensor(
            [mean_loss * n_element, n_element],
            dtype=torch.float64,
            device=device,
        )
        if distributed:
            dist.all_reduce(loss_stats, op=dist.ReduceOp.SUM)
        epoch_mean_loss = (loss_stats[0] / loss_stats[1]).item()
        base_model = model.module if distributed else model

        # scheduler.step()
        if is_main_process:
            writer.add_scalar("lr", schedule(e), e)
            writer.add_scalar("reverb_decay", base_model.reverb.decay.item(), e)
            writer.add_scalar("reverb_wet", base_model.reverb.wet.item(), e)
            if epoch_mean_loss < best_loss:
                best_loss = epoch_mean_loss
                torch.save(
                    base_model.state_dict(),
                    path.join(args.ROOT, args.NAME, "state.pth"),
                )

        mean_loss = 0
        n_element = 0

        if is_main_process and args.SAVE_EVAL_AUDIO:
            audio = torch.cat([s, y], -1).reshape(-1).detach().cpu().numpy()
            sf.write(
                path.join(args.ROOT, args.NAME, f"eval_{e:06d}.wav"),
                audio,
                config["preprocess"]["sampling_rate"],
            )

    if step >= args.STEPS:
        break

if is_main_process:
    writer.close()
    print(f"Training completed after {step} optimizer steps.")

if distributed:
    dist.destroy_process_group()
