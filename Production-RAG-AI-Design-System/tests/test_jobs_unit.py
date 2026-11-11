from jobs import backoff_seconds


def test_backoff_seconds():
    assert [backoff_seconds(n) for n in (1, 2, 3)] == [2, 4, 8]
