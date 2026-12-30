"""사람 단위로 나눈 상태 분류. 같은 사람의 구간이 학습과 시험에 함께 들어가지 않게 합니다."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def center_by_person(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """사람마다 자기 기록 전체의 평균을 뺍니다(정답은 쓰지 않음)."""
    _, index = np.unique(groups, return_inverse=True)
    means = np.stack([x[index == g].mean(axis=0) for g in range(index.max() + 1)])
    return x - means[index]


def accuracy_by_person(x: np.ndarray, truth: np.ndarray, groups: np.ndarray, model, folds: int = 10) -> np.ndarray:
    """사람을 folds 묶음으로 나눈 교차 검증의 사람별 정확도(%).

    한 묶음의 사람들은 학습에 전혀 쓰지 않고 시험만 합니다. 한 명씩 빼는 LOSO가 아니라 여러 명씩 빼는 GroupKFold입니다.
    표준화도 학습하는 사람들의 값으로만 합니다.
    """
    if not len(x) == len(truth) == len(groups):
        raise ValueError(f"특징({len(x)}), 정답({len(truth)}), 사람({len(groups)})의 길이가 다릅니다.")
    people = np.unique(groups)
    if len(people) < folds:
        raise ValueError(f"사람이 {len(people)}명이라 {folds}겹으로 나눌 수 없습니다.")
    guess = np.empty(len(truth), dtype=np.asarray(truth).dtype)
    for train, test in GroupKFold(folds).split(x, truth, groups):
        guess[test] = make_pipeline(StandardScaler(), model).fit(x[train], truth[train]).predict(x[test])
    return np.array([(guess == truth)[groups == g].mean() * 100 for g in people])
