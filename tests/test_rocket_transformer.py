import pickle

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import Pipeline

from heavyedge_classify.calibration import (
    IsotonicOvOCalibratedClassifierCV,
    SigmoidOvOCalibratedClassifierCV,
    TemperatureCalibratedClassifierCV,
)
from heavyedge_classify.model import _RocketTransformer, rocket_classifier


@pytest.mark.parametrize("architecture", ["rocket", "minirocket", "multirocket"])
def test_rocket_classifier_pipeline(architecture):
    model = rocket_classifier(architecture=architecture, cv=2)
    pipeline = model.estimator

    assert list(pipeline.named_steps) == ["rocket", "classifier"]
    assert pipeline.named_steps["rocket"].architecture == architecture
    assert pipeline.named_steps["rocket"].num_features is None
    assert isinstance(pipeline.named_steps["classifier"], RidgeClassifierCV)


def test_rocket_classifier_rejects_unknown_architecture():
    with pytest.raises(ValueError, match="Unsupported architecture"):
        rocket_classifier(architecture="unknown")


@pytest.mark.parametrize(
    ("calibration", "expected_type"),
    [
        ("sigmoid", CalibratedClassifierCV),
        ("isotonic", CalibratedClassifierCV),
        ("temperature", TemperatureCalibratedClassifierCV),
        ("sigmoid_ovo", SigmoidOvOCalibratedClassifierCV),
        ("isotonic_ovo", IsotonicOvOCalibratedClassifierCV),
    ],
)
def test_rocket_classifier_calibration_branch(calibration, expected_type):
    model = rocket_classifier(calibration=calibration, cv=2)

    assert isinstance(model, expected_type)
    if calibration in ("sigmoid", "isotonic"):
        assert model.method == calibration


@pytest.mark.parametrize(
    ("architecture", "size_argument"),
    [
        ("rocket", "n_kernels"),
        ("minirocket", "num_features"),
        ("multirocket", "num_features"),
    ],
)
def test_rocket_transformer_preserves_native_feature_default(
    architecture,
    size_argument,
):
    calls = []

    class ModelStub:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

        def to(self, device):
            return self

    transformer = _RocketTransformer(
        architecture=architecture,
        num_features=None,
        random_state=7,
    )
    transformer._make_model(seq_len=64, model_class=ModelStub)

    assert size_argument not in calls[0][1]


@pytest.mark.parametrize(
    ("architecture", "num_features", "expected_features"),
    [
        ("rocket", 8, 16),
        ("minirocket", 84, 84),
        ("multirocket", 672, 672),
    ],
)
def test_rocket_transformer_contract(
    architecture,
    num_features,
    expected_features,
    monkeypatch,
    tmp_path,
):

    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    rng = np.random.default_rng(42)
    X = rng.normal(size=(12, 64))
    transformer = _RocketTransformer(
        architecture=architecture,
        num_features=num_features,
        random_state=7,
    )

    assert transformer.fit(X) is transformer
    features = transformer.transform(X)
    cloned_features = clone(transformer).fit_transform(X)

    assert X.dtype == np.float64
    assert features.shape == (len(X), expected_features)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    np.testing.assert_allclose(cloned_features, features)

    # mod: Ensure MultiRocket uses its separately fitted difference branch.
    if architecture == "multirocket":
        batch = torch.from_numpy(
            np.ascontiguousarray(X.astype(np.float32)[:, np.newaxis, :])
        )
        with torch.inference_mode():
            expected = torch.cat(
                [
                    transformer.model_.branch_x(batch),
                    transformer.model_.branch_x_diff(torch.diff(batch, dim=-1)),
                ],
                dim=-1,
            ).numpy()
        np.testing.assert_allclose(features, expected)

    restored = pickle.loads(pickle.dumps(transformer))
    np.testing.assert_allclose(restored.transform(X), features)


def test_rocket_transformer_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    X = np.random.default_rng(42).normal(size=(8, 64))
    transformer = _RocketTransformer(
        architecture="minirocket",
        num_features=84,
        random_state=7,
    )

    with pytest.raises(NotFittedError):
        transformer.transform(X)

    with pytest.raises(ValueError, match="Unsupported architecture"):
        _RocketTransformer(architecture="unknown").fit(X)
    with pytest.raises(ValueError):
        transformer.fit(X[:, np.newaxis, :])

    transformer.fit(X)
    with pytest.raises(ValueError, match="features"):
        transformer.transform(X[:, :-1])


def test_rocket_transformer_calibrated_cv(monkeypatch, tmp_path):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    rng = np.random.default_rng(42)
    y = np.tile(np.arange(3), 8)
    X = rng.normal(size=(len(y), 64)) + y[:, np.newaxis]
    pipeline = Pipeline(
        [
            (
                "rocket",
                _RocketTransformer(
                    architecture="minirocket",
                    num_features=84,
                    random_state=7,
                ),
            ),
            ("classifier", RidgeClassifierCV(class_weight="balanced")),
        ]
    )
    model = CalibratedClassifierCV(estimator=pipeline, cv=2)

    probabilities = model.fit(X, y).predict_proba(X)
    fitted_transformers = [
        calibrated.estimator.named_steps["rocket"]
        for calibrated in model.calibrated_classifiers_
    ]

    assert probabilities.shape == (len(y), 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert len({id(transformer) for transformer in fitted_transformers}) == 2
    assert len({id(transformer.model_) for transformer in fitted_transformers}) == 2
