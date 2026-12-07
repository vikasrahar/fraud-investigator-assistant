import numpy as np
import pytest

from src.models import TorchNetwork, build_models, torch_available


@pytest.mark.skipif(not torch_available(), reason="PyTorch not installed")
def test_torch_network_learns_a_simple_rule():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 5))
    y = (X[:, 0] + X[:, 1] > 2.2).astype(int)
    model = TorchNetwork(epochs=12, seed=1).fit(X[:3000], y[:3000], X[3000:3500], y[3000:3500])
    from sklearn.metrics import average_precision_score
    assert average_precision_score(y[3500:], model.predict_proba(X[3500:])[:, 1]) > 0.7
    again = TorchNetwork(epochs=12, seed=1).fit(X[:3000], y[:3000], X[3000:3500], y[3000:3500])
    assert np.allclose(model.predict_proba(X[3500:]), again.predict_proba(X[3500:]), atol=1e-5)


def test_all_six_models_are_built(cfg):
    names = list(build_models(cfg))
    assert len(names) == (6 if torch_available() else 5) and "isolation_forest" in names
