"""Scheduler + Session behaviour with a fake engine (no GPU needed)."""

import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEngine, audio_for, token_ids  # noqa: E402

from openflux.scheduler import ClosedEvent, ErrorEvent, Scheduler, SchedulerFull, TickEvent  # noqa: E402
from openflux.session import Session  # noqa: E402


def make(engine=None, **kw):
    kw.setdefault("max_streams", 8)
    kw.setdefault("max_backlog_seconds", 60)
    sch = Scheduler(engine or FakeEngine(), idle_wait=0.005, **kw)
    sch.start()
    return sch


async def collect(session: Session, timeout: float = 10):
    """All events until ClosedEvent -> (tokens, errors)."""
    tokens, errors = [], []
    while True:
        ev = await asyncio.wait_for(session.next_event(), timeout)
        if isinstance(ev, TickEvent):
            tokens += token_ids(ev.tick)
        elif isinstance(ev, ErrorEvent):
            errors.append(ev.code)
        elif isinstance(ev, ClosedEvent):
            return tokens, errors


def test_concurrent_sessions_each_get_their_own_tokens_in_order():
    sch = make()

    async def client(i):
        s = Session(sch)
        want = [100 * i + k for k in range(20)]
        data = audio_for(want)
        for off in range(0, len(data), 999):  # odd packet size: int16 samples split across packets
            s.send_audio(data[off: off + 999])
            await asyncio.sleep(0)
        s.finish()
        return want, await collect(s)

    async def main():
        return await asyncio.gather(*(client(i) for i in range(1, 6)))

    try:
        for want, (got, errors) in asyncio.run(main()):
            assert errors == []
            assert got == want
        assert sch.stats.active_streams == 0
    finally:
        sch.stop()


def test_long_backlog_does_not_starve_other_streams():
    eng = FakeEngine(step_delay=0.005)  # rounds take time, so both streams are in before many steps
    sch = make(eng)

    async def main():
        big, small = Session(sch), Session(sch)
        big.send_audio(audio_for([1] * 50))
        small.send_audio(audio_for([2] * 5))
        big.finish()
        small.finish()
        await asyncio.gather(collect(big), collect(small))

    try:
        asyncio.run(main())
        order = [tok for _, tok in eng.log]
        # round-robin: the small stream's 5 steps all happen within the first ~10 steps
        assert max(i for i, t in enumerate(order) if t == 2) < 12, order[:15]
    finally:
        sch.stop()


def test_capacity_limit():
    sch = make(max_streams=2)

    async def main():
        Session(sch)
        Session(sch)
        with pytest.raises(SchedulerFull):
            Session(sch)

    try:
        asyncio.run(main())
        assert sch.stats.rejected_full == 1
    finally:
        sch.stop()


def test_stream_that_falls_behind_is_closed_with_error():
    sch = make(FakeEngine(step_delay=0.02), max_backlog_seconds=1.0)

    async def main():
        s = Session(sch)
        s.send_audio(audio_for([7] * 20))  # 3.2 s arrives at once; GPU "takes" 20 ms/step
        return await collect(s)

    try:
        tokens, errors = asyncio.run(main())
        assert errors == ["TOO_FAR_BEHIND"]
        assert sch.stats.dropped_lagging == 1 and sch.stats.active_streams == 0
    finally:
        sch.stop()


def test_cancel_frees_the_slot():
    sch = make(max_streams=1)

    async def main():
        s = Session(sch)
        s.send_audio(audio_for([1, 2, 3]))
        s.cancel()
        for _ in range(200):
            if sch.stats.active_streams == 0:
                break
            await asyncio.sleep(0.005)
        Session(sch)  # slot is free again

    try:
        asyncio.run(main())
    finally:
        sch.stop()


def test_failing_stream_does_not_affect_others():
    sch = make(FakeEngine(fail_on=(666,)))

    async def main():
        bad, good = Session(sch), Session(sch)
        bad.send_audio(audio_for([1, 666, 2]))
        good.send_audio(audio_for([5, 6, 7, 8]))
        bad.finish()
        good.finish()
        return await asyncio.gather(collect(bad), collect(good))

    try:
        (bad_tokens, bad_err), (good_tokens, good_err) = asyncio.run(main())
        assert bad_err == ["INTERNAL"] and bad_tokens == [1]
        assert good_err == [] and good_tokens == [5, 6, 7, 8]
        assert sch.stats.errors == 1
    finally:
        sch.stop()


# ---- Phase 4: batching ---------------------------------------------------------------------------
def _run_clients(sch, token_lists):
    async def client(want):
        s = Session(sch)
        s.send_audio(audio_for(want))
        s.finish()
        return await collect(s)

    async def main():
        return await asyncio.gather(*(client(w) for w in token_lists))

    return asyncio.run(main())


def test_ready_streams_are_stepped_together_in_one_batch():
    eng = FakeEngine(step_delay=0.002)
    sch = make(eng)
    try:
        wants = [[100 * i + k for k in range(1, 11)] for i in range(1, 7)]
        results = _run_clients(sch, wants)
        assert [r[0] for r in results] == wants and all(r[1] == [] for r in results)
        assert max(eng.batch_sizes) == 6  # all six streams shared a batch
        assert sch.stats.steps == 60 and sch.stats.batches < 60
        snap = sch.stats.snapshot()
        assert snap["steps"] == 60 and snap["recent_mean_batch_size"] > 1
    finally:
        sch.stop()


def test_max_batch_splits_a_round_into_several_batches():
    eng = FakeEngine()
    sch = make(eng, max_batch=2)
    try:
        wants = [[10 * i + k for k in range(1, 6)] for i in range(1, 6)]
        results = _run_clients(sch, wants)
        assert [r[0] for r in results] == wants
        assert max(eng.batch_sizes) <= 2
    finally:
        sch.stop()


def test_failed_batch_call_closes_that_batch_only():
    eng = FakeEngine(step_delay=0.02)  # slow steps: b can lag a by at most one step
    eng.fail_batch_on = {666}
    sch = make(eng, max_batch=2)

    async def main():
        a, b = Session(sch), Session(sch)
        # 666 comes a few steps in, so a and b are stepping in lockstep (same batch) by then
        a.send_audio(audio_for([1, 2, 3, 666, 4]))
        b.send_audio(audio_for([5, 6, 7, 8, 9, 10]))
        a.finish()
        b.finish()
        await asyncio.sleep(0.2)  # a and b fail together; c starts afterwards and is unaffected
        c = Session(sch)
        c.send_audio(audio_for([7, 8]))
        c.finish()
        return await asyncio.gather(collect(a), collect(b), collect(c))

    try:
        (ta, ea), (tb, eb), (tc, ec) = asyncio.run(main())
        assert ea == ["INTERNAL"] and eb == ["INTERNAL"] and ta == [1, 2, 3]
        assert tb in ([5, 6], [5, 6, 7])  # b stops where the shared batch failed
        assert ec == [] and tc == [7, 8]
        assert sch.stats.errors == 2 and sch.stats.active_streams == 0
    finally:
        sch.stop()


def test_new_audio_of_many_streams_is_ingested_in_one_call():
    eng = FakeEngine(step_delay=0.02)  # slow steps: audio of all streams piles up between rounds
    sch = make(eng)

    async def main():
        ss = [Session(sch) for _ in range(4)]
        for k, s in enumerate(ss):
            s.send_audio(audio_for([k + 1] * 3))
        await asyncio.sleep(0.03)  # the scheduler is now busy stepping; new audio piles up meanwhile
        for k, s in enumerate(ss):
            s.send_audio(audio_for([k + 1] * 3))
            s.finish()
        return await asyncio.gather(*(collect(s) for s in ss))

    try:
        res = asyncio.run(main())
        assert [r for r in res] == [([k + 1] * 6, []) for k in range(4)]
        assert max(eng.ingest_sizes) == 4  # all four streams' audio went in together
    finally:
        sch.stop()


def test_failed_batched_ingest_closes_those_streams_only():
    eng = FakeEngine()
    sch = make(eng)

    async def main():
        await asyncio.sleep(0.05)
        eng.fail_ingest = True
        a, b = Session(sch), Session(sch)
        a.send_audio(audio_for([1, 2]))
        b.send_audio(audio_for([3, 4]))
        a.finish()
        b.finish()
        ra, rb = await asyncio.gather(collect(a), collect(b))
        c = Session(sch)
        c.send_audio(audio_for([5, 6]))
        c.finish()
        return ra, rb, await collect(c)

    try:
        (ta, ea), (tb, eb), (tc, ec) = asyncio.run(main())
        # a and b were in the failed feature call (or one of them ingested alone, before the other)
        assert "INTERNAL" in ea + eb
        assert ec == [] and tc == [5, 6]
        assert sch.stats.active_streams == 0
    finally:
        sch.stop()
