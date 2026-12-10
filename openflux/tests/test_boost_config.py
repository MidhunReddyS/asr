"""Phrase-boosting settings (no models)."""

from openflux.stt.nemo.models import boost_phrases_from


def test_phrases_from_list_and_file(tmp_path):
    f = tmp_path / "boost.txt"
    f.write_text("Hyderabad\n# cities\nchennai  # dup, other case\n\nBengaluru\n", encoding="utf-8")
    assert boost_phrases_from(" Chennai, flight ,,", str(f)) == ["Chennai", "flight", "Hyderabad", "Bengaluru"]


def test_no_phrases_means_off():
    assert boost_phrases_from("", "") == []
