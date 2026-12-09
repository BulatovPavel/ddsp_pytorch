import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from .core import mlp, gru, scale_function, remove_above_nyquist, upsample
from .core import harmonic_synth, amp_to_impulse_response, fft_convolve
from .core import resample
import math


class InstrumentAdaIN(nn.Module):
    def __init__(self, embedding_size, hidden_size):
        super().__init__()
        self.affine = nn.Linear(embedding_size, hidden_size * 2)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, hidden, instrument_embedding):
        scale, bias = self.affine(instrument_embedding).chunk(2, dim=-1)
        hidden = (1 + scale.unsqueeze(1)) * hidden + bias.unsqueeze(1)
        return F.leaky_relu(hidden)


class Reverb(nn.Module):
    def __init__(self, length, sampling_rate, initial_wet=0, initial_decay=5):
        super().__init__()
        self.length = length
        self.sampling_rate = sampling_rate

        self.noise = nn.Parameter((torch.rand(length) * 2 - 1).unsqueeze(-1))
        self.decay = nn.Parameter(torch.tensor(float(initial_decay)))
        self.wet = nn.Parameter(torch.tensor(float(initial_wet)))

        t = torch.arange(self.length) / self.sampling_rate
        t = t.reshape(1, -1, 1)
        self.register_buffer("t", t)

    def build_impulse(self):
        t = torch.exp(-nn.functional.softplus(-self.decay) * self.t * 500)
        noise = self.noise * t
        impulse = noise * torch.sigmoid(self.wet)
        impulse[:, 0] = 1
        return impulse

    def forward(self, x):
        lenx = x.shape[1]
        impulse = self.build_impulse()
        impulse = nn.functional.pad(impulse, (0, 0, 0, lenx - self.length))

        x = fft_convolve(x.squeeze(-1), impulse.squeeze(-1)).unsqueeze(-1)

        return x


class DDSP(nn.Module):
    def __init__(self, hidden_size, n_harmonic, n_bands, sampling_rate,
                 block_size, n_instruments=1, instrument_embedding_size=32):
        super().__init__()
        self.register_buffer("sampling_rate", torch.tensor(sampling_rate))
        self.register_buffer("block_size", torch.tensor(block_size))

        self.in_mlps = nn.ModuleList([
            mlp(1, hidden_size, 3),
            mlp(1, hidden_size, 3),
        ])
        self.gru = gru(2, hidden_size)
        self.out_mlp = mlp(hidden_size + 2, hidden_size, 3)
        self.instrument_embedding = nn.Embedding(
            n_instruments,
            instrument_embedding_size,
        )
        self.instrument_adain = nn.ModuleList([
            InstrumentAdaIN(instrument_embedding_size, hidden_size)
            for _ in range(3)
        ])

        self.proj_matrices = nn.ModuleList([
            nn.Linear(hidden_size, n_harmonic + 1),
            nn.Linear(hidden_size, n_bands),
        ])

        self.reverb = Reverb(sampling_rate, sampling_rate)

        self.register_buffer("cache_gru", torch.zeros(1, 1, hidden_size))
        self.register_buffer("phase", torch.zeros(1))

    def _get_instrument_embedding(
        self,
        pitch: torch.Tensor,
        instrument_id: Optional[torch.Tensor],
    ):
        if instrument_id is None:
            instrument_id = torch.zeros(
                pitch.shape[0],
                dtype=torch.long,
                device=pitch.device,
            )
        elif instrument_id.dim() == 0:
            instrument_id = instrument_id.expand(pitch.shape[0])
        return self.instrument_embedding(instrument_id.long())

    def _decode(self, hidden, instrument_embedding):
        hidden = self.out_mlp[0](hidden)
        hidden = self.out_mlp[1](hidden)
        hidden = self.instrument_adain[0](hidden, instrument_embedding)
        hidden = self.out_mlp[3](hidden)
        hidden = self.out_mlp[4](hidden)
        hidden = self.instrument_adain[1](hidden, instrument_embedding)
        hidden = self.out_mlp[6](hidden)
        hidden = self.out_mlp[7](hidden)
        hidden = self.instrument_adain[2](hidden, instrument_embedding)
        return hidden

    def forward(
        self,
        pitch,
        loudness,
        instrument_id: Optional[torch.Tensor] = None,
    ):
        instrument_embedding = self._get_instrument_embedding(pitch, instrument_id)
        hidden = torch.cat([
            self.in_mlps[0](pitch),
            self.in_mlps[1](loudness),
        ], -1)
        hidden = torch.cat([self.gru(hidden)[0], pitch, loudness], -1)
        hidden = self._decode(hidden, instrument_embedding)

        # harmonic part
        param = scale_function(self.proj_matrices[0](hidden))

        total_amp = param[..., :1]
        amplitudes = param[..., 1:]

        amplitudes = remove_above_nyquist(
            amplitudes,
            pitch,
            self.sampling_rate,
        )
        amplitudes /= amplitudes.sum(-1, keepdim=True)
        amplitudes *= total_amp

        amplitudes = upsample(amplitudes, self.block_size)
        pitch = upsample(pitch, self.block_size)

        harmonic = harmonic_synth(pitch, amplitudes, self.sampling_rate)

        # noise part
        param = scale_function(self.proj_matrices[1](hidden) - 5)

        impulse = amp_to_impulse_response(param, self.block_size)
        noise = torch.rand(
            impulse.shape[0],
            impulse.shape[1],
            self.block_size,
        ).to(impulse) * 2 - 1

        noise = fft_convolve(noise, impulse).contiguous()
        noise = noise.reshape(noise.shape[0], -1, 1)

        signal = harmonic + noise

        #reverb part
        signal = self.reverb(signal)

        return signal

    def realtime_forward(
        self,
        pitch,
        loudness,
        instrument_id: Optional[torch.Tensor] = None,
    ):
        instrument_embedding = self._get_instrument_embedding(pitch, instrument_id)
        hidden = torch.cat([
            self.in_mlps[0](pitch),
            self.in_mlps[1](loudness),
        ], -1)

        gru_out, cache = self.gru(hidden, self.cache_gru)
        self.cache_gru.copy_(cache)

        hidden = torch.cat([gru_out, pitch, loudness], -1)
        hidden = self._decode(hidden, instrument_embedding)

        # harmonic part
        param = scale_function(self.proj_matrices[0](hidden))

        total_amp = param[..., :1]
        amplitudes = param[..., 1:]

        amplitudes = remove_above_nyquist(
            amplitudes,
            pitch,
            self.sampling_rate,
        )
        amplitudes /= amplitudes.sum(-1, keepdim=True)
        amplitudes *= total_amp

        amplitudes = upsample(amplitudes, self.block_size)
        pitch = upsample(pitch, self.block_size)

        n_harmonic = amplitudes.shape[-1]
        omega = torch.cumsum(2 * math.pi * pitch / self.sampling_rate, 1)

        omega = omega + self.phase
        self.phase.copy_(omega[0, -1, 0] % (2 * math.pi))

        omegas = omega * torch.arange(1, n_harmonic + 1).to(omega)

        harmonic = (torch.sin(omegas) * amplitudes).sum(-1, keepdim=True)

        # noise part
        param = scale_function(self.proj_matrices[1](hidden) - 5)

        impulse = amp_to_impulse_response(param, self.block_size)
        noise = torch.rand(
            impulse.shape[0],
            impulse.shape[1],
            self.block_size,
        ).to(impulse) * 2 - 1

        noise = fft_convolve(noise, impulse).contiguous()
        noise = noise.reshape(noise.shape[0], -1, 1)

        signal = harmonic + noise

        return signal