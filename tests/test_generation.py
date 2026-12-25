import numpy as np
import torch

from ancestral.generation import mel
from ancestral.generation.model import Denoiser, schedule


def test_mel_inversion_keeps_pitch(tone):
    y = mel.to_audio(mel.to_mel(tone(3000, mel.SR, 1.5)), iterations=30)
    peak = np.fft.rfftfreq(len(y), 1 / mel.SR)[np.abs(np.fft.rfft(y)).argmax()]
    assert abs(peak - 3000) < 120
    assert np.abs(y).max() <= 0.81


def test_despeckle_removes_dots_and_keeps_lines():
    img = np.zeros((128, 128), np.float32)
    img[60, 10:90] = 1
    img[20, 20] = img[100, 50] = 1
    out = mel.despeckle(img)
    assert out[60, 10:90].all() and out[20, 20] == out[100, 50] == 0


def test_denoiser_shapes_and_guidance():
    net = Denoiser(cond=19, w=16).eval()
    x, t, c = torch.randn(2, 1, mel.N_MELS, mel.FRAMES), torch.tensor([0.3, 0.9]), torch.randn(2, 19)
    assert net(x, t, c).shape == x.shape
    hidden = torch.zeros(2, 1)
    assert torch.allclose(net(x, t, c, hidden), net(x, t, -c, hidden))  # hidden means hidden
    y = net.sample(c, (mel.N_MELS, mel.FRAMES), steps=3, generator=torch.Generator().manual_seed(0))
    assert y.shape == x.shape and 0 <= y.min() and y.max() <= 1


def test_schedule_keeps_total_power():
    a, b = schedule(torch.linspace(0, 1, 9))
    assert torch.allclose(a**2 + b**2, torch.ones(9)) and a[0] == 1
