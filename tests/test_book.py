from orderflow_lab.book import BookSynchronizer, OrderBook, book_to_row


def ev(U, u, b=(), a=()):
    return {"U": U, "u": u, "b": [list(x) for x in b], "a": [list(x) for x in a]}


SNAP = {"lastUpdateId": 100, "bids": [["10.0", "1"], ["9.9", "2"]], "asks": [["10.1", "1"], ["10.2", "3"]]}


def test_zero_quantity_removes_level():
    ob = OrderBook()
    ob.apply([["10", "1"], ["9", "2"]], [["11", "1"]])
    ob.apply([["10", "0"]], [])
    assert ob.best()[0] == (9.0, 2.0)


def test_sync_drops_old_events_and_applies_bridging_event():
    s = BookSynchronizer()
    s.on_event(ev(90, 95, b=[("10.0", "5")]))  # older than snapshot -> dropped
    s.on_event(ev(96, 101, b=[("10.0", "7")]))  # bridges lastUpdateId+1 = 101
    s.on_event(ev(102, 102, a=[("10.1", "0")]))
    assert s.on_snapshot(SNAP)
    assert s.synced and s.last_u == 102
    assert s.book.bids[10.0] == 7.0
    assert s.book.best()[1] == (10.2, 3.0)


def test_snapshot_too_old_is_rejected():
    s = BookSynchronizer()
    s.on_event(ev(150, 151))
    assert not s.on_snapshot(SNAP)
    assert s.needs_snapshot


def test_gap_triggers_resync():
    s = BookSynchronizer()
    assert s.on_snapshot(SNAP)
    assert s.on_event(ev(101, 103, b=[("10.0", "4")]))
    assert not s.on_event(ev(105, 106))  # 104 missing
    assert s.needs_snapshot and s.resyncs == 1
    # new snapshot that covers the buffered event resynchronises
    assert s.on_snapshot({"lastUpdateId": 105, "bids": [["10", "1"]], "asks": [["11", "1"]]})
    assert s.synced and s.last_u == 106


def test_row_needs_full_depth():
    ob = OrderBook()
    ob.apply([["10", "1"]], [["11", "1"]])
    assert book_to_row(ob, 2, 0) is None
    row = book_to_row(ob, 1, 5)
    assert row == {"ts": 5, "bid_px_1": 10.0, "bid_sz_1": 1.0, "ask_px_1": 11.0, "ask_sz_1": 1.0}
