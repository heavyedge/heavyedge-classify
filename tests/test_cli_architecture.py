import argparse
import csv
import importlib
import logging
import pickle
import sys
import types

import numpy as np
import pytest

import heavyedge_classify.api as classify_api

# mod: Use private test-only feature sizes for two real CLI training smoke tests.
_SMALL_FEATURES = {"rocket": 8, "minirocket": 84}


class _ProfilesStub:
    def __init__(self, X):
        self._X = X

    def x(self):
        return np.arange(self._X.shape[1])

    def __getitem__(self, key):
        return self._X.copy(), None, None


# mod: Isolate CLI parsing from optional HeavyEdge I/O dependencies in unit tests.
def _train_parser(monkeypatch):
    class CommandStub:
        def __init__(self, name, logger):
            self._name = name
            self._logger = logger

        @property
        def name(self):
            return self._name

        @property
        def logger(self):
            return self._logger

    def register_command_stub(name, description):
        return lambda command_class: command_class

    heavyedge_stub = types.ModuleType("heavyedge")
    cli_stub = types.ModuleType("heavyedge.cli")
    command_stub = types.ModuleType("heavyedge.cli.command")
    command_stub.Command = CommandStub
    command_stub.register_command = register_command_stub
    monkeypatch.setitem(sys.modules, "heavyedge", heavyedge_stub)
    monkeypatch.setitem(sys.modules, "heavyedge.cli", cli_stub)
    monkeypatch.setitem(sys.modules, "heavyedge.cli.command", command_stub)

    classify_plugin = importlib.import_module("heavyedge_classify.plugins.classify")
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    command = classify_plugin.ClassifyTrainCommand(
        "classify-train", logging.getLogger(__name__)
    )
    command.add_parser(subparsers)
    return parser, subparsers, command


# mod: Verify architecture choices, default, and terminal help without training.
def test_classify_train_architecture_parser(monkeypatch):
    parser, subparsers, _ = _train_parser(monkeypatch)
    base_args = ["classify-train", "profiles.h5", "labels.npy"]

    assert parser.parse_args(base_args).architecture == "minirocket"
    for architecture in ("rocket", "minirocket", "multirocket"):
        args = parser.parse_args(base_args + ["--architecture", architecture])
        assert args.architecture == architecture

    help_message = subparsers.choices["classify-train"].format_help()
    assert "--architecture {rocket,minirocket,multirocket}" in help_message
    assert "default='minirocket'" in help_message

    with pytest.raises(SystemExit):
        parser.parse_args(base_args + ["--architecture", "unknown"])


# mod: Verify NPY/CSV parsing and train options without fitting a model.
@pytest.mark.parametrize("label_format", ["npy", "csv"])
def test_classify_train_command_forwards_architecture(
    label_format,
    tmp_path,
    monkeypatch,
):
    parser, _, command = _train_parser(monkeypatch)
    labels_path = tmp_path / f"labels.{label_format}"
    output_path = tmp_path / f"model-{label_format}.pkl"
    expected_labels = np.array(["zero", "one"])
    if label_format == "csv":
        with open(labels_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["label"])
            writer.writerows([[label] for label in expected_labels])
    else:
        np.save(labels_path, expected_labels)
    args = parser.parse_args(
        [
            "classify-train",
            "profiles.h5",
            str(labels_path),
            "--architecture",
            "multirocket",
            "--n-jobs=-1",
            "-o",
            str(output_path),
        ]
    )

    captured = {}

    def train_stub(profiles, labels, **kwargs):
        captured.update(kwargs)
        captured["labels"] = labels
        return {"trained": True}

    io_stub = types.ModuleType("heavyedge.io")
    io_stub.ProfileData = lambda path: path
    monkeypatch.setitem(sys.modules, "heavyedge.io", io_stub)
    monkeypatch.setattr(classify_api, "classify_train", train_stub)

    command.run(args)

    assert captured["architecture"] == "multirocket"
    assert captured["n_jobs"] == -1
    np.testing.assert_array_equal(captured["labels"], expected_labels)
    assert output_path.exists()


# mod: Train the default and one non-default CLI architecture end to end.
@pytest.mark.parametrize(
    ("architecture_args", "expected_architecture"),
    [
        ([], "minirocket"),
        (["--architecture", "rocket"], "rocket"),
    ],
)
def test_classify_train_command_end_to_end(
    architecture_args,
    expected_architecture,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    parser, _, command = _train_parser(monkeypatch)
    labels_path = tmp_path / f"labels-{expected_architecture}.npy"
    output_path = tmp_path / f"model-{expected_architecture}.pkl"
    rng = np.random.default_rng(42)
    labels = np.tile(np.arange(2), 6)
    X = rng.normal(size=(len(labels), 64)) + labels[:, np.newaxis]
    np.save(labels_path, labels)
    args = parser.parse_args(
        [
            "classify-train",
            "profiles.h5",
            str(labels_path),
            "--n-splits=2",
            "--normalized",
            *architecture_args,
            "-o",
            str(output_path),
        ]
    )

    real_factory = classify_api.rocket_classifier

    def small_model_factory(**kwargs):
        model = real_factory(**kwargs)
        model.estimator.set_params(
            rocket__num_features=_SMALL_FEATURES[kwargs["architecture"]]
        )
        return model

    io_stub = types.ModuleType("heavyedge.io")
    io_stub.ProfileData = lambda path: _ProfilesStub(X)
    monkeypatch.setitem(sys.modules, "heavyedge.io", io_stub)
    monkeypatch.setattr(
        classify_api,
        "rocket_classifier",
        small_model_factory,
    )

    command.run(args)

    with open(output_path, "rb") as f:
        model = pickle.load(f)
    probabilities = model.predict_proba(X)
    assert model.estimator.named_steps["rocket"].architecture == expected_architecture
    assert probabilities.shape == (len(X), 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
