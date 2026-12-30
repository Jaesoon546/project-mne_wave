"""분류: 사람 단위로 나누는지, 우연 수준이 맞는지 확인합니다."""

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from eeganalysis import classify

GROUPS = np.repeat(np.arange(20), 10)
TRUTH = np.tile([0, 1], 100)


def test_center_by_person():
    x = np.arange(200.0)[:, None] + 1000 * GROUPS[:, None]
    centered = classify.center_by_person(x, GROUPS)
    assert max(abs(centered[GROUPS == g].mean()) for g in range(20)) < 1e-9


def test_real_effect_is_learned(rng):
    x = TRUTH[:, None] * 5 + rng.normal(size=(200, 1))
    assert classify.accuracy_by_person(x, TRUTH, GROUPS, LogisticRegression()).mean() > 95


def test_memorising_a_person_does_not_help(rng):
    """정답이 사람마다 정해져 있고 특징은 사람의 표시뿐이면, 처음 보는 사람은 맞힐 수 없어야 합니다."""
    truth = rng.integers(0, 2, 20)[GROUPS]
    x = rng.normal(size=(20, 5))[GROUPS]
    score = classify.accuracy_by_person(x, truth, GROUPS, KNeighborsClassifier(1))
    assert score.mean() < 85 and KNeighborsClassifier(1).fit(x, truth).score(x, truth) == 1


def test_input_errors():
    with pytest.raises(ValueError):
        classify.accuracy_by_person(np.zeros((5, 1)), TRUTH, GROUPS, DummyClassifier())
    with pytest.raises(ValueError, match="나눌 수 없"):
        classify.accuracy_by_person(np.zeros((200, 1)), TRUTH, GROUPS, DummyClassifier(), folds=30)
