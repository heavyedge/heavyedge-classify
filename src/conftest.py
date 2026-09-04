import os
import pickle

import numpy as np
from heavyedge import ProfileData

from heavyedge_classify.model import rocket_classifier
from heavyedge_classify.samples import (
    clean_all_samples,
    get_sample_path,
    make_all_samples,
)
from heavyedge_classify.samples.recipes import RECIPES


def _save_small_test_model(path):
    with ProfileData(get_sample_path("Profiles.h5")) as profiles:
        x = profiles.x()
        X, _, _ = profiles[:]
    X /= np.trapezoid(X, x, axis=1)[..., np.newaxis]

    labels = np.load(get_sample_path("labels.npy"))
    model = rocket_classifier(cv=2, random_state=0)
    model.estimator.set_params(rocket__num_features=84)
    model.fit(X, labels)

    with open(path, "wb") as f:
        pickle.dump(model, f)


if int(os.getenv("HEAVYEDGE_TEST_REBUILD", 1)):
    print("\nRe-building package data...")
    clean_all_samples()
    RECIPES["model.pkl"] = _save_small_test_model
    make_all_samples(progress=True)
    print("Finished re-building.")
