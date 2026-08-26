import numpy as np
import pytest

import heavyedge_classify.api as classify_api


class _ProfilesStub:
    def __init__(self, X):
        self._X = X

    def x(self):
        return np.arange(self._X.shape[1])

    def __getitem__(self, key):
        return self._X.copy(), None, None


class _ModelStub:
    def fit(self, X, y):
        self.X_ = X
        self.y_ = y
        return self


# mod: Verify classify_train preserves the default and forwards explicit choices.
@pytest.mark.parametrize(
    ("call_kwargs", "expected_architecture"),
    [
        ({}, "minirocket"),
        ({"architecture": "multirocket"}, "multirocket"),
    ],
)
def test_classify_train_forwards_architecture(
    call_kwargs,
    expected_architecture,
    monkeypatch,
):
    factory_kwargs = {}

    def model_factory(**kwargs):
        factory_kwargs.update(kwargs)
        return _ModelStub()

    monkeypatch.setattr(classify_api, "rocket_classifier", model_factory)
    X = np.arange(24, dtype=float).reshape(4, 6)
    labels = np.array([0, 1, 0, 1])

    model = classify_api.classify_train(
        _ProfilesStub(X),
        labels,
        normalize=False,
        **call_kwargs,
    )

    assert factory_kwargs["architecture"] == expected_architecture
    np.testing.assert_array_equal(model.X_, X)
    np.testing.assert_array_equal(model.y_, labels)
