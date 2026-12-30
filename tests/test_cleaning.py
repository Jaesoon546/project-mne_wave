"""모의 깜빡임을 넣은 기록에서 ICA·회귀가 깜빡임만 줄이는지 확인합니다."""

import numpy as np
import pytest

from eeganalysis import cleaning, config, signals


@pytest.mark.parametrize("method", [cleaning.by_ica, cleaning.by_regression])
def test_methods_remove_blinks_and_keep_the_rest(toy_raw, method):
    raw, blinks = toy_raw
    base = signals.filtered(raw, config.ICA_BAND)
    front, back = signals.region(raw, 4, back=False), signals.region(raw, 3)
    assert set(back) == {"O1", "Oz", "O2"}
    untouched = cleaning.scores(base, base, blinks, front, back)
    assert untouched["깜빡임 폭 감소(%)"] == 0 and untouched["깜빡임 없는 구간의 변화(%)"] == 0
    result = cleaning.scores(base, method(base, base), blinks, front, back)
    assert result["깜빡임 폭 감소(%)"] > 80 and result["깜빡임 없는 구간의 변화(%)"] < 10


def test_eye_component_follows_the_threshold(toy_raw):
    raw, _ = toy_raw
    base = signals.filtered(raw, config.ICA_BAND)
    model, chosen, match = cleaning.eye_components(base)
    assert chosen == [int(np.argmax(match))] and match.max() > 0.9
    assert model.n_components_ == 15  # 평균 재참조가 차원 하나를 없앱니다.
    assert cleaning.eye_components(base, limit=1.01)[1] == []


def test_original_record_is_not_changed(toy_raw):
    raw, _ = toy_raw
    before = raw.get_data().copy()
    signals.filtered(raw, config.ICA_BAND)
    np.testing.assert_array_equal(before, raw.get_data())
