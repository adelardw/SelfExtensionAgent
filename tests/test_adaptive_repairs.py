from experiments.release_replay.adaptive import key, route


class Example:
    domain = "swe"
    name = "choose"

    def code(self):
        return "def choose(x):", "return x"


def test_repeated_ast_switches_representation():
    c = Example()
    anchor = {"draft": "return x+1"}
    calls = [{"body": anchor["draft"], "bad": {"0": "AssertionError"}}]
    assert route(c, calls, anchor, "repair")[:2] == ("edit", "return x+1")
    calls.append({"body": "return x + 1 # same", "bad": {"0": "AssertionError"}})
    assert route(c, calls, anchor, "repair")[:2] == ("body", "return x")
    assert key("return x+1") != key("return x-1")


def test_independent_worker_gets_no_previous_draft_or_diagnostics():
    c = Example()
    calls = [{"body": "return secret", "bad": {"0": "SecretError"}}]
    result = route(c, calls, {"draft": "return secret"}, "reason")
    assert result[:2] == ("body", "return x") and result[-1] == {}
    assert "secret" not in repr(result).lower()
