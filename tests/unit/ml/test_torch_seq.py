"""The three sequence encoders: shapes, session-safe windows and a learnable signal."""

from __future__ import annotations

import numpy as np
import pytest

from hft_forecast.core.errors import ConfigError
from hft_forecast.ml.base import N_CLASSES
from hft_forecast.ml.models.torch_seq import TorchSeq, TorchSeqParams, session_windows

pytest.importorskip("torch")

SESSION_BARS = 200
CLOCK = "f_seconds_since_open"


def _fold(sessions: int = 12, rng_seed: int = 0):
    """Two features over whole sessions; the label is the first feature's own sign.

    The signal sits in the last bar of the window, so every encoder can reach it.
    """
    rng = np.random.default_rng(rng_seed)
    clock = np.tile(np.arange(1, SESSION_BARS + 1) * 5.0, sessions)
    signal = rng.normal(size=sessions * SESSION_BARS)
    noise = rng.normal(size=sessions * SESSION_BARS)
    x = np.column_stack([signal, noise, clock])
    y_ret = signal * 2.0
    y_dir = np.sign(y_ret).astype(np.int64)
    return x, y_dir, y_ret


def _model(encoder: str) -> TorchSeq:
    model = TorchSeq(
        TorchSeqParams(
            encoder=encoder,
            lookback=8,
            hidden=16,
            epochs=6,
            batch_size=64,
            train_stride=1,
            learning_rate=0.01,
        )
    )
    model.set_feature_names(("f_signal", "f_noise", CLOCK))
    return model


def test_windows_never_cross_a_session() -> None:
    """The mask is false for steps that belong to the previous session."""
    clock = np.array([5.0, 10.0, 15.0, 5.0, 10.0])  # a new session at position 3
    index, valid = session_windows(clock, 3)
    assert valid[2].tolist() == [True, True, True]  # 5, 10, 15 of session one
    assert valid[3].tolist() == [False, False, True]  # only its own bar
    assert index[0].tolist() == [0, 0, 0]  # clipped at the start of the array


@pytest.mark.parametrize("encoder", ["gru", "lstm", "tcn"])
def test_each_encoder_fits_and_predicts(encoder: str) -> None:
    """Shapes are right and the fitted model beats a zero prediction on the training signal."""
    x, y_dir, y_ret = _fold()
    model = _model(encoder)
    model.fit(x, y_dir, y_ret, None, seed=7)
    probabilities, predicted = model.predict(x)
    assert probabilities.shape == (len(x), N_CLASSES)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert predicted.shape == (len(x),)
    assert np.abs(y_ret - predicted).mean() < np.abs(y_ret).mean()
    assert np.corrcoef(y_ret, predicted)[0, 1] > 0.5


def test_unknown_encoder_is_rejected() -> None:
    x, y_dir, y_ret = _fold(sessions=4)
    model = _model("transformer")
    with pytest.raises(ConfigError, match="unknown encoder"):
        model.fit(x, y_dir, y_ret, None, seed=1)


def test_without_the_clock_feature_the_fold_is_one_session() -> None:
    """No clock means no boundaries to find, so it still fits (and says so in the log)."""
    x, y_dir, y_ret = _fold(sessions=4)
    model = _model("gru")
    model.set_feature_names(("f_signal", "f_noise", "f_other"))
    model.fit(x, y_dir, y_ret, None, seed=1)
    assert model.predict(x)[1].shape == (len(x),)


def test_predicting_before_fitting_is_rejected() -> None:
    with pytest.raises(ConfigError, match="must be fitted"):
        _model("gru").predict(np.zeros((4, 3)))


CODE = "f_instrument_code"


def _two_name_fold(sessions: int = 16, rng_seed: int = 0):
    """Alternating sessions of two names whose labels have *opposite* signs.

    No shared head can fit both, so this separates a per-name head from one pooled head.
    """
    rng = np.random.default_rng(rng_seed)
    clock = np.tile(np.arange(1, SESSION_BARS + 1) * 5.0, sessions)
    signal = rng.normal(size=sessions * SESSION_BARS)
    noise = rng.normal(size=sessions * SESSION_BARS)
    # one code per session, alternating, so every batch sees both names
    code = np.repeat(np.where(np.arange(sessions) % 2 == 0, 111.0, 222.0), SESSION_BARS)
    x = np.column_stack([signal, noise, clock, code])
    y_ret = signal * 2.0 * np.where(code == 111.0, 1.0, -1.0)
    return x, np.sign(y_ret).astype(np.int64), y_ret


def _named_model(**params) -> TorchSeq:
    model = TorchSeq(
        TorchSeqParams(
            encoder="gru",
            lookback=8,
            hidden=16,
            batch_size=64,
            train_stride=1,
            learning_rate=0.01,
            **{"epochs": 12, **params},
        )
    )
    model.set_feature_names(("f_signal", "f_noise", CLOCK, CODE))
    return model


def test_per_name_head_fits_a_sign_that_flips_by_name() -> None:
    """Two names with opposite labels: per-name weights fit them, one shared head cannot."""
    x, y_dir, y_ret = _two_name_fold()
    shared = _named_model()
    conditioned = _named_model(stock_embedding=4, per_name_head=True)
    scores = []
    for model in (shared, conditioned):
        model.fit(x, y_dir, y_ret, None, seed=0)
        _, predicted = model.predict(x)
        scores.append(abs(np.corrcoef(predicted, y_ret)[0, 1]))
    assert scores[1] > 0.5, f"conditioned model did not learn the per-name sign: {scores[1]:.3f}"
    assert scores[1] > scores[0] + 0.2, f"shared {scores[0]:.3f} vs conditioned {scores[1]:.3f}"


def test_the_instrument_code_never_reaches_the_encoder() -> None:
    """The code is an embedding index, so the encoder sees one column fewer than the matrix."""
    x, y_dir, y_ret = _two_name_fold(sessions=4)
    model = _named_model(stock_embedding=4, epochs=1)
    model.fit(x, y_dir, y_ret, None, seed=0)
    index, valid = model._windows(x)
    window = model._batch(x, np.arange(8), index, valid)
    assert window.shape[2] == x.shape[1] - 1
    assert model._names(x, np.arange(SESSION_BARS * 2)).unique().numel() == 2


def test_conditioning_needs_the_instrument_feature_set() -> None:
    """Asking for an embedding without the code feature is a config error, not a silent fallback."""
    x, y_dir, y_ret = _fold(sessions=4)
    model = _model("gru")  # feature names without the code column
    model.params = TorchSeqParams(encoder="gru", lookback=8, hidden=16, stock_embedding=4)
    with pytest.raises(ConfigError, match="instrument"):
        model.fit(x, y_dir, y_ret, None, seed=0)
