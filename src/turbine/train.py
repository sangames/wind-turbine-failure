"""Train the candidate networks, pick one on validation data, and test it once.

    python -m turbine.train --train data/Train.csv --test data/Test.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import numpy as np

from .data import FEATURES, SEED, load_labelled, split
from .evaluate import best_threshold, report
from .prepare import Preparer

# name: (layer sizes, batch normalisation, dropout, class weights)
CANDIDATES = {
    "plain": ([64, 32], False, 0.0, False),
    "dropout": ([64, 32], False, 0.25, False),
    "batchnorm": ([128, 64, 32], True, 0.25, False),
    "class_weights": ([64, 32, 16], True, 0.25, True),
}


def build(sizes: list[int], batchnorm: bool, dropout: float) -> keras.Model:
    model = keras.Sequential([keras.Input(shape=(len(FEATURES),))])
    for position, size in enumerate(sizes):
        model.add(keras.layers.Dense(size, activation="relu"))
        if position < 2:
            if batchnorm:
                model.add(keras.layers.BatchNormalization())
            if dropout:
                model.add(keras.layers.Dropout(dropout))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return model


def score(model: keras.Model, rows: np.ndarray) -> np.ndarray:
    return model.predict(rows, batch_size=1024, verbose=0).ravel()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/Train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/Test.csv"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    x_train, x_val, y_train, y_val = split(*load_labelled(args.train))
    preparer = Preparer.fit(x_train)
    a_train, a_val = preparer.transform(x_train), preparer.transform(x_val)
    share = float(y_train.mean())
    weights = {0: 0.5 / (1 - share), 1: 0.5 / share}

    validation, best = {}, None
    for name, (sizes, batchnorm, dropout, weighted) in CANDIDATES.items():
        keras.utils.set_random_seed(SEED)
        model = build(sizes, batchnorm, dropout)
        model.fit(
            a_train, y_train.to_numpy(), validation_data=(a_val, y_val.to_numpy()),
            epochs=args.epochs, batch_size=64, verbose=0,
            class_weight=weights if weighted else None,
            callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)],
        )
        scores = score(model, a_val)
        threshold = best_threshold(y_val, scores)
        validation[name] = {"threshold": threshold, **report(y_val, scores, threshold)}
        print(name, validation[name])
        if best is None or validation[name]["f2"] > validation[best[0]]["f2"]:
            best = (name, model)

    name, model = best
    threshold = validation[name]["threshold"]
    x_test, y_test = load_labelled(args.test)
    test = report(y_test, score(model, preparer.transform(x_test)), threshold)
    print("test", name, test)

    args.models.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    model.save(args.models / "model.keras")
    preparer.save(args.models / "preparer.json")
    (args.models / "settings.json").write_text(json.dumps({"model": name, "threshold": threshold}, indent=2))
    (args.reports / "metrics.json").write_text(json.dumps({"chosen": name, "validation": validation, "test": test}, indent=2))


if __name__ == "__main__":
    main()
