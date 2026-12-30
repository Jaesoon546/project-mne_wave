"""실행 도구: 번호 고르기, 실패 기록."""

import nbformat
import pytest

import run_all
from eeganalysis import config


def notebook(path, code):
    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(code)]), path)


def test_choose_by_number(tmp_path):
    for name in ("00_a", "05_b"):
        notebook(tmp_path / f"{name}.ipynb", "1")
    assert [p.name for p in run_all.choose([], tmp_path)] == ["00_a.ipynb", "05_b.ipynb"]
    assert [p.name for p in run_all.choose(["05"], tmp_path)] == ["05_b.ipynb"]
    with pytest.raises(ValueError, match="99"):
        run_all.choose(["99"], tmp_path)


def test_failure_is_reported_and_original_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    path = tmp_path / "00_a.ipynb"
    notebook(path, "raise ValueError('일부러 낸 오류')")
    before = path.read_bytes()
    assert "일부러 낸 오류" in run_all.execute(path)
    assert path.read_bytes() == before and (tmp_path / "실패_00_a.ipynb").exists()
