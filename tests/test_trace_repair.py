import pytest

from experiments.release_replay.trace_repair import correction

BODY = "if not valid:\n    raise ValueError('bad input')"
TEST = "with pytest.raises(TypeError):\n    f(None)"


def test_change_only_the_traced_exception():
    result = correction(BODY, TEST, "T2E2", "ValueError", "Requires TypeError.", "")
    assert result == BODY.replace("ValueError", "TypeError")


@pytest.mark.parametrize("test,location,error,issue", [
    (TEST, "T0E2", "ValueError", "Requires TypeError."),
    (TEST, "T2E1", "ValueError", "Requires TypeError."),
    (TEST, "T2E2", "IndexError", "Requires TypeError."),
    (TEST, "T2E2", "ValueError", "Requires KeyError."),
    (TEST.replace("TypeError", "choose()"), "T2E2", "ValueError", "choose()"),
    (TEST.replace("TypeError", "mod.Bad"), "T2E2", "ValueError", "mod.Bad"),
])
def test_abstain(test, location, error, issue):
    assert correction(BODY, test, location, error, issue, "") is None
