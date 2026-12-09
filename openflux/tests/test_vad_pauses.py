"""VadState.first_pause_after: which pauses Smart Turn is asked about (no models)."""

from openflux.engine.vad import SAMPLE_RATE, VadState


def state(changes, processed_s):
    st = VadState()
    st.changes.extend(changes)
    st.samples = int(processed_s * SAMPLE_RATE)
    return st


def test_a_pause_that_already_ended_still_counts():
    # speech 0.1-0.52, pause 0.52-0.86 (0.34 s), speech again: audio arrived in one burst
    st = state([(0.1, True), (0.52, False), (0.86, True)], processed_s=1.2)
    assert st.first_pause_after(None, 0.2) == 0.52


def test_short_pauses_and_judged_pauses_are_skipped():
    st = state([(0.1, True), (0.5, False), (0.6, True), (1.0, False), (1.5, True), (2.0, False)], processed_s=2.1)
    assert st.first_pause_after(None, 0.2) == 1.0  # 0.5-0.6 is too short
    assert st.first_pause_after(1.0, 0.2) is None  # 2.0- has lasted only 0.1 s so far
    st.samples = int(2.25 * SAMPLE_RATE)
    assert st.first_pause_after(1.0, 0.2) == 2.0  # ongoing, now long enough
