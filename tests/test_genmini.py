import json

import numpy as np
import pytest
import torch
from PIL import Image

from genmini import data, training
from genmini.cli import main
from genmini.evaluation import Evaluator, frechet
from genmini.models import GAN, MODELS, VAE, Diffusion
from genmini.report import tile


@pytest.fixture(scope="session")
def digits():
    return data.load()


@pytest.fixture(scope="session")
def evaluator(digits):
    return Evaluator(digits)


def test_data_split(digits):
    assert len(digits.train_x) + len(digits.test_x) == 1797
    assert digits.train_x.min() == -1 and digits.train_x.max() == 1
    assert set(digits.test_y.tolist()) == set(range(10))


@pytest.mark.parametrize("name", MODELS)
def test_sample_shape_and_range(name):
    images = MODELS[name]().eval().sample(torch.arange(10))
    assert images.shape == (10, 64)
    assert images.isfinite().all() and images.abs().max() <= 1.0001


def test_vae_kl_matches_torch(digits):
    torch.manual_seed(0)
    model = VAE()
    x, y = digits.train_x[:32], digits.train_y[:32]
    mean, log_var = model.encode(x, y)
    normal = torch.distributions.Normal
    expected = torch.distributions.kl_divergence(
        normal(mean, (0.5 * log_var).exp()), normal(0.0, 1.0)
    ).sum(1).mean()
    assert model.losses(x, y)["KL"].item() == pytest.approx(expected.item(), rel=1e-4)


def test_gan_losses_train_only_their_own_network(digits):
    model = GAN()
    x, y = digits.train_x[:16], digits.train_y[:16]
    model.discriminator_loss(x, y).backward()
    assert all(p.grad is None for p in model.generator.parameters())
    assert all(p.grad is not None for p in model.discriminator.parameters())


def test_diffusion_schedule_and_noise():
    model = Diffusion()
    assert model.alpha_bar[0] > 0.99 and model.alpha_bar[-1] < 0.01
    assert (model.alpha_bar.diff() < 0).all()
    x, noise = torch.ones(2, 64), torch.zeros(2, 64)
    mixed = model.add_noise(x, torch.tensor([0, 199]), noise)
    assert mixed[0, 0] > 0.99 and mixed[1, 0] < 0.1


def test_diffusion_sampler_recovers_known_image(monkeypatch):
    """잡음을 완벽히 맞히는 모델이라면 원본이 정확히 나와야 합니다."""
    model = Diffusion()
    target = torch.linspace(-1, 1, 64)

    def oracle(x, t, y):
        bar = model.alpha_bar[t][:, None]
        return (x - bar.sqrt() * target) / (1 - bar).sqrt()

    monkeypatch.setattr(model, "predict_noise", oracle)
    images, history = model.sample(torch.arange(3), keep_steps=5)
    assert torch.allclose(images, target.expand(3, -1), atol=1e-3)
    assert len(history) == 6


def test_frechet_known_values():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5000, 3))
    assert frechet(a, a) == pytest.approx(0, abs=1e-6)
    assert frechet(a, a + 2) == pytest.approx(12, rel=1e-6)
    assert frechet(a, a * 3) == pytest.approx(4 * np.trace(np.cov(a.T)) + 4 * (a.mean(0)**2).sum())


def test_evaluator_separates_good_and_bad(digits, evaluator):
    real = evaluator.score(digits.test_x, digits.test_y)
    assert real.accuracy > 0.97 and real.diversity == pytest.approx(1) and real.copies < 0.02
    assert evaluator.score(digits.train_x, digits.train_y).copies == 1
    noise = evaluator.score(torch.rand(500, 64) * 2 - 1, torch.arange(500) % 10)
    assert noise.accuracy < 0.3 and noise.distance > 10
    means = torch.stack([digits.train_x[digits.train_y == c].mean(0) for c in range(10)])
    assert evaluator.score(means.repeat(20, 1), torch.arange(200) % 10).diversity < 0.01


@pytest.mark.parametrize(("name", "epochs"), [("vae", 40), ("gan", 120), ("diffusion", 60)])
def test_training_learns_digits(name, epochs, digits, evaluator):
    model, history = training.train(name, digits, epochs=epochs)
    score = evaluator.score_model(model, count=300)
    assert score.accuracy > 0.75 and score.distance < 10
    assert all(len(v) == epochs for v in history["curves"].values())


def test_training_is_reproducible(digits):
    first, _ = training.train("vae", digits, epochs=2, seed=3)
    second, _ = training.train("vae", digits, epochs=2, seed=3)
    for a, b in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(a, b)


def test_save_and_load(tmp_path, digits):
    model, history = training.train("gan", digits, epochs=1)
    training.save(tmp_path / "m.pt", "gan", model, history)
    loaded, again = training.load(tmp_path / "m.pt")
    y = torch.arange(10)
    torch.manual_seed(1)
    expected = model.sample(y)
    torch.manual_seed(1)
    assert torch.equal(loaded.sample(y), expected)
    assert again == history


def test_tile_layout():
    images = torch.stack([torch.full((64,), -1.0), torch.full((64,), 1.0)])
    sheet = np.array(tile(images, 2, scale=1))
    assert sheet.shape == (8, 17)
    assert (sheet[:, :8] == 0).all() and (sheet[:, 9:] == 255).all()


def test_cli(tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["compare", "--epochs", "2", "-o", str(out)]) == 0
    assert set(json.loads((out / "scores.json").read_text("utf-8"))) == {"real", *MODELS}
    assert (out / "report.html").read_text("utf-8").count("<img") == 6
    picture = tmp_path / "n.png"
    assert main(["draw", "2025", "--model", str(out / "gan.pt"), "-o", str(picture)]) == 0
    assert Image.open(picture).size == (350, 350)
    assert main(["draw", "1", "--model", str(tmp_path / "none.pt")]) == 1
    assert "genmini compare" in capsys.readouterr().err
    (tmp_path / "bad.pt").write_bytes(b"not a model")
    assert main(["draw", "1", "--model", str(tmp_path / "bad.pt")]) == 1
