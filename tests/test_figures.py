"""The figures read their numbers from docs/MAC_LOG.md; these pin that reading to known values."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from make_figures import final_pass_data, num, ouro_data, table  # noqa: E402


def test_final_pass_numbers_come_from_the_log():
    d = final_pass_data()
    assert d["kl"]["WikiText"] == {"pass1": 0.865, "pass2": 0.572, "random": 0.601, "own": 0.084, "other": [0.091, 0.091]}
    assert d["kl"]["GSM8K reference"]["other"] == [0.091, 0.083]      # WikiText's vector, then the generated set's
    assert dict(d["dose"])[1.0] == 89 and dict(d["dose"])[-1.0] == -79 and len(d["dose"]) == 9


def test_ouro_numbers_come_from_the_log():
    d = ouro_data()
    assert d["sizes"] == [2048, 4096, 8192] and d["paper_size"] == 32768
    assert d["fvu"][0] == [0.199, 0.742, 0.790, 0.796] and d["fvu"][3][3] == 0.344
    assert d["per_loop"] == [0.824, 0.827, 0.819] and d["shared"] == [0.776, 0.797, 0.806]
    assert (d["paper_shared"], d["paper_per_loop"]) == (0.810, 0.782)


def test_table_lookup_fails_loudly():
    assert num("0.500 ± 0.005") == 0.5
    with pytest.raises(ValueError):
        table("no such entry", "Loss")
