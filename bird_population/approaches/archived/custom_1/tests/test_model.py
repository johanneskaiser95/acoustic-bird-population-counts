import numpy as np, pytest, torch
import torch.nn.functional as F
import config as C
from model import CallEncoder, SetCounter


def net(seed: int) -> SetCounter:
    torch.manual_seed(seed)
    return SetCounter().eval()


def emb(*shape) -> torch.Tensor:
    return F.normalize(torch.randn(*shape, C.EMB_DIM), dim=-1)


@pytest.mark.parametrize("seed", [0, 1, 2])
@torch.no_grad()
def test_permutation_invariant(seed):
    m, e = net(seed), emb(1, 57)
    assert torch.allclose(m(e), m(e[:, torch.randperm(57)]), atol=1e-5)


@torch.no_grad()
def test_padding_mask():
    m, a, b = net(0), emb(1, 23), emb(1, 50)
    E = torch.cat([torch.cat([a, 5 * torch.randn(1, 27, C.EMB_DIM)], 1), b])          # garbage in the padding
    mask = torch.zeros(2, 50, dtype=torch.bool); mask[0, 23:] = True
    out = m(E, mask)
    assert torch.allclose(out, torch.cat([m(a), m(b)]), atol=1e-5)


@pytest.mark.parametrize("seed", [0, 1, 2])
@torch.no_grad()
def test_size_invariant(seed):
    """Every call twice -> same log N: N cannot be read off the number of calls."""
    m, e = net(seed), emb(1, 40)
    assert (m(e) - m(e.repeat_interleave(2, dim=1))).abs().item() < 0.05


@torch.no_grad()
def test_encoder_gain_invariant():
    """Amplitude is not a feature (distance to the microphone): x and 0.1 x embed the same."""
    torch.manual_seed(0)
    enc = CallEncoder(C.SPECIES["hadada"]["bands"]).eval()
    x = 0.1 * torch.randn(3, int(1.5 * C.SR))
    e1, e2 = enc(x), enc(0.1 * x)
    assert e1.shape == (3, C.EMB_DIM) and torch.allclose(e1.norm(dim=1), torch.ones(3))
    assert torch.allclose(e1, e2, atol=1e-4)


@pytest.mark.parametrize("name", ["supcon", "triplet"])
def test_pairwise_losses(name):
    """WP-309 losses: finite gradients, and embeddings grouped by label score lower than shuffled labels."""
    from model import LOSSES
    torch.manual_seed(0)
    loss, y = LOSSES[name](), torch.arange(8).repeat_interleave(4)
    c = F.normalize(torch.randn(8, C.EMB_DIM), dim=1)
    e = F.normalize(c[y] + 0.1 * torch.randn(32, C.EMB_DIM), dim=1).requires_grad_()
    v = loss(e, y); v.backward()
    assert torch.isfinite(e.grad).all()
    assert v.item() < loss(e.detach(), y[torch.randperm(32)]).item()
