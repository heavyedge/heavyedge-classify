import pickle

import numpy as np
import pytest

from heavyedge_classify.calibration import (
    _SKLEARN_GE_1_8,
    TemperatureCalibratedClassifierCV,
)
from heavyedge_classify.model import rocket_classifier

# mod: Keep real model tests small without exposing a public feature-count option.
_SMALL_FEATURES = {
    "rocket": 8,
    "minirocket": 84,
    "multirocket": 672,
}
_CALIBRATIONS = (
    "sigmoid",
    "isotonic",
    "temperature",
    "sigmoid_ovo",
    "isotonic_ovo",
)


@pytest.fixture(scope="module")
def classification_data():
    rng = np.random.default_rng(42)
    y = np.tile(np.arange(3), 8)
    X = rng.normal(size=(len(y), 64)) + y[:, np.newaxis]
    return X, y


def _small_classifier(architecture="minirocket", calibration="sigmoid"):
    model = rocket_classifier(
        architecture=architecture,
        calibration=calibration,
        cv=2,
        random_state=7,
    )
    model.estimator.set_params(rocket__num_features=_SMALL_FEATURES[architecture])
    return model


# mod: Fit only three sigmoid architectures plus four extra MiniRocket calibrations.
@pytest.fixture(scope="module")
def fitted_models(classification_data):
    X, y = classification_data
    architectures = {
        architecture: _small_classifier(architecture=architecture).fit(X, y)
        for architecture in _SMALL_FEATURES
    }
    calibrations = {"sigmoid": architectures["minirocket"]}
    calibrations.update(
        {
            calibration: _small_classifier(calibration=calibration).fit(X, y)
            for calibration in _CALIBRATIONS
            if calibration != "sigmoid"
        }
    )
    return {"architectures": architectures, "calibrations": calibrations}


# mod: Exercise all architectures with sigmoid and validate probability output.
@pytest.mark.parametrize("architecture", _SMALL_FEATURES)
def test_architecture_models(
    architecture,
    classification_data,
    fitted_models,
):
    X, y = classification_data
    model = fitted_models["architectures"][architecture]
    probabilities = model.predict_proba(X)

    assert model.classes_.shape == (len(np.unique(y)),)
    assert probabilities.shape == (len(X), len(model.classes_))
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)


# mod: Exercise every calibration only with the default MiniRocket architecture.
@pytest.mark.parametrize("calibration", _CALIBRATIONS)
def test_calibration_methods(calibration, classification_data, fitted_models):
    X, _ = classification_data
    model = fitted_models["calibrations"][calibration]
    probabilities = model.predict_proba(X)

    assert probabilities.shape == (len(X), len(model.classes_))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)


# mod: Round-trip each fitted architecture and compare classes and prediction shape.
@pytest.mark.parametrize("architecture", _SMALL_FEATURES)
def test_model_pickle_round_trip(
    architecture,
    classification_data,
    fitted_models,
):
    X, _ = classification_data
    model = fitted_models["architectures"][architecture]
    probabilities = model.predict_proba(X)
    restored = pickle.loads(pickle.dumps(model))
    restored_probabilities = restored.predict_proba(X)

    np.testing.assert_array_equal(restored.classes_, model.classes_)
    assert restored_probabilities.shape == probabilities.shape
    np.testing.assert_allclose(restored_probabilities, probabilities)


def test_temperature_calibration_alias():
    if _SKLEARN_GE_1_8:
        model = TemperatureCalibratedClassifierCV(estimator="estimator", cv=2, n_jobs=3)
    else:
        with pytest.deprecated_call(match="TemperatureCalibratedClassifierCV"):
            model = TemperatureCalibratedClassifierCV(
                estimator="estimator", cv=2, n_jobs=3
            )

    assert isinstance(model, TemperatureCalibratedClassifierCV)
    assert model.estimator == "estimator"
    assert model.cv == 2
    assert model.n_jobs == 3
