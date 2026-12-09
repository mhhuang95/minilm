import torch

from minilm.config import ModelConfig
from minilm.model import GPT
from minilm.sample import generate

CFG = ModelConfig(vocab_size=128, block_size=32, n_layer=2, n_head=2, n_embd=64)


def test_forward_shapes_and_loss():
    model = GPT(CFG)
    x = torch.randint(0, 128, (4, 32))
    logits, loss = model(x, targets=x)
    assert logits.shape == (4, 32, 128)
    assert loss.ndim == 0 and loss.item() > 0
    logits2, loss2 = model(x)
    assert logits2.shape == (4, 32, 128) and loss2 is None


def test_initial_loss_near_uniform():
    model = GPT(CFG)
    x = torch.randint(0, 128, (8, 32))
    _, loss = model(x, targets=x)
    import math
    assert abs(loss.item() - math.log(128)) < 1.0, \
        f"fresh model should be near ln(vocab)={math.log(128):.2f}, got {loss.item():.2f}"


def test_causality():
    model = GPT(CFG).eval()
    x = torch.randint(0, 128, (1, 32))
    x2 = x.clone()
    x2[0, 20] = (x2[0, 20] + 1) % 128  # edit a future token
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x2)
    assert torch.allclose(a[0, :20], b[0, :20], atol=1e-5), \
        "logits before position 20 must not change when token 20 changes"
    assert not torch.allclose(a[0, 20:], b[0, 20:], atol=1e-5), \
        "logits from position 20 on should change"


def test_generate():
    model = GPT(CFG).eval()
    prompt = torch.randint(0, 128, (2, 5))
    rng = torch.Generator().manual_seed(0)
    out = generate(model, prompt, max_new_tokens=10, temperature=1.0, rng=rng)
    assert out.shape == (2, 15)
    assert torch.equal(out[:, :5], prompt)
    # greedy is deterministic even without a generator
    g1 = generate(model, prompt, 10, temperature=0.0)
    g2 = generate(model, prompt, 10, temperature=0.0)
    assert torch.equal(g1, g2)


def test_param_count_sane():
    model = GPT(CFG)
    n = model.num_params()
    assert 100_000 < n < 2_000_000, f"unexpected param count {n}"
