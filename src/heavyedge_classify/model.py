"""Rocket-family probabilistic classifiers for 1D signals."""

import numbers
import warnings

import numpy as np
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted, validate_data

from .calibration import (
    IsotonicOvOCalibratedClassifierCV,
    SigmoidOvOCalibratedClassifierCV,
    TemperatureCalibratedClassifierCV,
)

# mod: Export the generalized v2 factory without a legacy function alias.
__all__ = [
    "rocket_classifier",
]


# mod: Adapt HeavyEdge profiles to tsai's PyTorch Rocket feature extractors.
class _RocketTransformer(TransformerMixin, BaseEstimator):
    """Private sklearn adapter for tsai's PyTorch Rocket feature extractors."""

    _ARCHITECTURES = ("rocket", "minirocket", "multirocket")
    # mod: Match each tsai extractor's kernel and difference-branch minimum.
    _MIN_SEQUENCE_LENGTHS = {"rocket": 8, "minirocket": 9, "multirocket": 10}
    _CHUNK_SIZE = 1024

    def __init__(
        self,
        architecture="minirocket",
        num_features=None,
        random_state=0,
    ):
        self.architecture = architecture
        self.num_features = num_features
        self.random_state = random_state

    # mod: Load tsai lazily before seeding so first import cannot consume the seed.
    def _get_model_class(self):
        if self.architecture == "rocket":
            from tsai.models.ROCKET_Pytorch import ROCKET

            return ROCKET

        if self.architecture == "minirocket":
            from tsai.models.MINIROCKET_Pytorch import MiniRocketFeatures

            return MiniRocketFeatures

        from tsai.models.MultiRocketPlus import MultiRocketBackbonePlus

        return MultiRocketBackbonePlus

    def _make_model(self, seq_len, model_class):
        device = torch.device("cpu")

        if self.architecture == "rocket":
            kwargs = {"device": device}
            if self.num_features is not None:
                kwargs["n_kernels"] = self.num_features
            return model_class(1, seq_len, **kwargs)

        if self.architecture == "minirocket":
            kwargs = {"random_state": self.random_state}
            if self.num_features is not None:
                kwargs["num_features"] = self.num_features
            return model_class(1, seq_len, **kwargs).to(device)

        kwargs = {}
        if self.num_features is not None:
            kwargs["num_features"] = self.num_features
        return model_class(1, seq_len, **kwargs).to(device)

    def _fit_model(self, X, model_class):
        self.model_ = self._make_model(X.shape[-1], model_class)

        if self.architecture == "minirocket":
            self.model_.fit(X)
        elif self.architecture == "multirocket":
            self.model_.branch_x.fit(X)
            self.model_.branch_x_diff.fit(np.diff(X, axis=-1))

        self.model_.eval()

    def fit(self, X, y=None):
        """Fit the selected Rocket feature extractor."""
        if self.architecture not in self._ARCHITECTURES:
            raise ValueError(f"Unsupported architecture: {self.architecture}")
        if self.num_features is not None:
            if not isinstance(self.num_features, numbers.Integral):
                raise TypeError("num_features must be an integer or None")
            minimum = {
                "rocket": 1,
                "minirocket": 84,
                "multirocket": 672,
            }[self.architecture]
            if self.num_features < minimum:
                raise ValueError(
                    f"num_features must be at least {minimum} for "
                    f"{self.architecture}"
                )
        if self.random_state is not None and not isinstance(
            self.random_state, numbers.Integral
        ):
            raise TypeError("random_state must be an integer or None")

        # mod: Keep the public 2D profile input while validating sequence length.
        minimum_length = self._MIN_SEQUENCE_LENGTHS[self.architecture]
        X = validate_data(
            self,
            X,
            reset=True,
            dtype=np.float32,
            ensure_all_finite=True,
            ensure_min_features=minimum_length,
        )

        # mod: Convert (samples, length) profiles to tsai's float32 3D input.
        X = np.ascontiguousarray(X[:, np.newaxis, :])

        # mod: Seed tsai's global NumPy/PyTorch draws without leaking RNG state.
        model_class = self._get_model_class()
        if self.random_state is None:
            self._fit_model(X, model_class)
        else:
            numpy_state = np.random.get_state()
            try:
                np.random.seed(self.random_state)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(int(self.random_state))
                    self._fit_model(X, model_class)
            finally:
                np.random.set_state(numpy_state)

        return self

    def transform(self, X):
        """Transform 1D profiles into Rocket features."""
        check_is_fitted(self, "model_")
        X = validate_data(
            self,
            X,
            reset=False,
            dtype=np.float32,
            ensure_all_finite=True,
        )

        # mod: Apply the same automatic input conversion used during fitting.
        X = np.ascontiguousarray(X[:, np.newaxis, :])

        # mod: Bound PyTorch inference memory without adding a public batch option.
        features = []
        self.model_.eval()
        with torch.inference_mode():
            for start in range(0, len(X), self._CHUNK_SIZE):
                batch = torch.from_numpy(X[start : start + self._CHUNK_SIZE])
                # mod: Work around tsai 0.4.1 forwarding diff data to branch_x.
                if self.architecture == "multirocket":
                    output = torch.cat(
                        [
                            self.model_.branch_x(batch),
                            self.model_.branch_x_diff(torch.diff(batch, dim=-1)),
                        ],
                        dim=-1,
                    )
                else:
                    output = self.model_(batch)
                output = output.reshape(len(batch), -1)
                features.append(output.cpu().numpy())
        return np.concatenate(features, axis=0)


# mod: Generalize the public model factory across the three tsai architectures.
def rocket_classifier(
    architecture="minirocket",
    cv=5,
    calibration="sigmoid",
    n_jobs=None,
    verbose=False,
    random_state=0,
    n_splits=None,
):
    """Rocket-family probabilistic classifier of 1D signals.

    Parameters
    ----------
    architecture : {"rocket", "minirocket", "multirocket"}, default="minirocket"
        tsai/PyTorch feature extractor placed before the scikit-learn
        classifier. MiniRocket is used when this argument is omitted.
    cv : int, iterable, or cross-validation generator, default=5
        Cross-validation strategy.
        If an integer is passed, it is the number of folds for stratified k-fold CV.
    calibration : {"sigmoid", "isotonic", "temperature", "sigmoid_ovo", "isotonic_ovo"}
        Calibration method for the classifier.
    n_jobs : int, default=None
        Number of jobs to run in parallel.
    verbose : bool, default=False
        Prints pipeline steps.
    random_state : int, default=0
        Random seed for reproducibility.
    n_splits : int, optional
        Number of splits for cross-validation.
        If passed, overrides *cv*.

        .. deprecated:: 1.4.0
            The *n_splits* parameter is deprecated and will be removed in a future
            version. Use *cv* instead.

    Returns
    -------
    model
        Rocket-family probabilistic classifier.

    Notes
    -----
    The initial tsai/PyTorch feature-extraction implementation runs on the CPU.
    Ridge classification and probability calibration remain scikit-learn
    pipeline steps.

    Examples
    --------
    >>> from heavyedge import ProfileData
    >>> from heavyedge_classify.samples import get_sample_path
    >>> from heavyedge_classify.model import rocket_classifier
    >>> import numpy as np
    >>> model = rocket_classifier(cv=5, random_state=42)
    >>> X, _, _ = ProfileData(get_sample_path("Profiles.h5"))[:]
    >>> y = np.load(get_sample_path("labels.npy"))
    >>> model.fit(X[:5], y[:5])
    CalibratedClassifierCV(...)
    """
    # mod: Reject unknown architectures when constructing, before any model fit.
    if architecture not in _RocketTransformer._ARCHITECTURES:
        allowed = ", ".join(_RocketTransformer._ARCHITECTURES)
        raise ValueError(
            f"Unsupported architecture: {architecture}. Expected one of: {allowed}"
        )

    if n_splits is not None:
        warnings.warn(
            (
                "n_splits is deprecated and will be removed in a future version. "
                "Use cv instead."
            ),
            DeprecationWarning,
            stacklevel=2,
        )
        cv = n_splits
    # mod: Replace aeon's MiniRocket step with the private tsai/PyTorch adapter.
    pipeline = Pipeline(
        [
            (
                "rocket",
                _RocketTransformer(
                    architecture=architecture,
                    random_state=random_state,
                ),
            ),
            ("classifier", RidgeClassifierCV(class_weight="balanced")),
        ],
        verbose=verbose,
    )
    if isinstance(cv, int):
        cv = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    if calibration in ("sigmoid", "isotonic"):
        model = CalibratedClassifierCV(
            estimator=pipeline,
            method=calibration,
            cv=cv,
            n_jobs=n_jobs,
        )
    elif calibration == "temperature":
        model = TemperatureCalibratedClassifierCV(
            estimator=pipeline,
            cv=cv,
            n_jobs=n_jobs,
        )
    elif calibration == "sigmoid_ovo":
        model = SigmoidOvOCalibratedClassifierCV(
            estimator=pipeline,
            cv=cv,
            n_jobs=n_jobs,
        )
    elif calibration == "isotonic_ovo":
        model = IsotonicOvOCalibratedClassifierCV(
            estimator=pipeline,
            cv=cv,
            n_jobs=n_jobs,
        )
    else:
        raise ValueError(f"Unsupported calibration method: {calibration}")
    return model
