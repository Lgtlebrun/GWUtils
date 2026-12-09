import pytest

from GWUtils.models_gw import GWEvent
from GWUtils.query_utils import (
    query_cbc,
    query_gwtc_events,
    query_latest_gwtc_dataset,
    query_superevent,
    validate_CBC,
)


def _fake_gwtc_event(monkeypatch):
    """Replace GWTCEvent by a stub that records the names it is given (no network)."""
    built = []

    def fake(names, client=None, classification=True):
        built.append(names)
        return [GWEvent(superevent_id=f"S{i}", gw_id=name) for i, name in enumerate(names)]

    monkeypatch.setattr("GWUtils.models_gw.GWTCEvent", fake)
    return built


def test_gwtc_selection_is_resolved_to_event_names(monkeypatch):
    built = _fake_gwtc_event(monkeypatch)
    monkeypatch.setattr("GWUtils.query_utils.query_latest_gwtc_dataset", lambda query: ["GW1-v1", "GW2-v2"])
    events = query_gwtc_events("network-matched-filter-snr > 10")
    assert built == [["GW1-v1", "GW2-v2"]] and len(events) == 2


def test_gwtc_list_of_names_is_used_as_is(monkeypatch):
    built = _fake_gwtc_event(monkeypatch)
    query_gwtc_events(["GW170817", "GW190521"])
    assert built == [["GW170817", "GW190521"]]


def test_gwosc_selection_string_is_sent_as_one_condition(monkeypatch):
    sent = []

    def fake_query_events(select):
        sent.append(select)
        return ["GW1-v1", "GW1-v2", "GW2-v1"]

    monkeypatch.setattr("GWUtils.query_utils.datasets.query_events", fake_query_events)
    names = query_latest_gwtc_dataset("network-matched-filter-snr >= 10")
    assert sent == [["network-matched-filter-snr >= 10"]]
    assert sorted(names) == ["GW1-v2", "GW2-v1"]


def test_failed_gwosc_query_raises(monkeypatch):
    def unreachable(**kwargs):
        raise ConnectionError("no network")

    monkeypatch.setattr("GWUtils.query_utils.datasets.find_datasets", unreachable)
    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        query_latest_gwtc_dataset(None, max_attempts=2)


def test_query():
    sid = "S250328ae"
    ss = query_superevent(sid)

    assert len(ss) == 1
    assert ss[0].superevent_id == sid  # Simple check


def test_query_cbc():
    sid = "S250328ae"
    ss = query_cbc(sid)

    print(f"DEBUG {ss[0].classification}")
    assert len(ss) == 1
    for ev in ss:
        assert ev.group == "CBC"


# def test_query_many_cbc():
#     query = 'far < 1e-9 label: SKYMAP_READY'
#     ss = query_cbc(query)

#     assert len(ss) > 1
#     for ev in ss :
#         assert ev.group == 'CBC'
