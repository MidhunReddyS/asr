import pytest
from pydantic import ValidationError

from openflux.protocol import ListenParams, TurnEvent, TurnInfo


def test_defaults():
    p = ListenParams()
    assert p.sample_rate == 16000
    assert p.eager_eot_threshold is None


def test_eager_above_eot_rejected():
    with pytest.raises(ValidationError):
        ListenParams(eot_threshold=0.6, eager_eot_threshold=0.8)


def test_turninfo_serialises_event_name():
    msg = TurnInfo(
        request_id="r",
        sequence_id=1,
        event=TurnEvent.EndOfTurn,
        turn_index=0,
        audio_window_start=0.0,
        audio_window_end=1.2,
        transcript="hello",
        end_of_turn_confidence=0.9,
    )
    data = msg.model_dump(mode="json")
    assert data["type"] == "TurnInfo"
    assert data["event"] == "EndOfTurn"
