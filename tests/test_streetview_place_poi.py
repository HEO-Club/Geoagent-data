from types import SimpleNamespace

import pytest

from tool._call_control import CallControl, current_call
from tool.contract import Observation, RuntimeContext
from tool.streetview_query import _place_poi as resolver


QUALIFIED = "Example Gallery, Rennes, France"


def locality(name="Rennes", address="Rennes, Brittany, France", level="city", lon=-1.68):
    return {"name": name, "formatted_address": address, "match_level": level, "location": {"lat": 48.11, "lon": lon}}


def place(identifier=17, **tags):
    return {"type": "node", "id": identifier, "lat": 48.11, "lon": -1.68, "tags": tags}


def search(monkeypatch, *, scopes, features, query=QUALIFIED):
    requests = []

    def geocode(*, purpose, inputs, ctx):
        assert inputs["query"] == ", ".join(query.split(", ")[1:])
        assert inputs["country_code"] == "FR"
        assert "area" not in inputs
        return scopes if isinstance(scopes, Observation) else Observation(ok=True, result={"results": scopes})

    def lookup(request):
        requests.append(request)
        if isinstance(features, Exception):
            raise features
        return {"elements": features}

    monkeypatch.setattr(resolver, "geocode", geocode)
    ctx = RuntimeContext(active_area="unrelated earlier locality", extras={"osm_query_provider": SimpleNamespace(query=lookup)})
    result = resolver.resolve_scoped_poi(query, purpose="test", country_code="FR", ctx=ctx)
    return result, requests


def test_scoped_poi_uses_matching_locality_and_qualified_osm_alias(monkeypatch):
    features = [place(name="Galerie Exemple", **{"alt_name:en": "Example Gallery"})]
    result, requests = search(monkeypatch, scopes=[locality()], features=features)
    assert result.ok and len(requests) == 1
    ql = requests[0].ql
    assert "nwr.near(area.local)" in ql and "is_in(" in ql and "->.near;" in ql
    assert 'nwr["alt_name:en"](47.' in ql and '(if:lrs_in("Example Gallery",t["alt_name:en"]))' in ql
    assert "[~" not in ql and ql.index("if(near.count(nwr)>0)") < ql.index("is_in(")
    assert 'node["name"="Rennes"]["place"](47.' in ql and "out ids 1;" in ql
    assert '["addr:city"' in ql and '["boundary"="administrative"]' in ql
    assert result.result["results"][0]["matched_name"] == "Example Gallery"
    assert result.result["applied"]["scope_query"] == "Rennes, France"


def test_overpass_query_matches_a_whole_member_of_the_alias_list(monkeypatch):
    # Apply the emitted candidate selectors as the upstream server would.
    # An equality test on the entire tag value must fail this example.
    feature = place(name="Local Gallery", alt_name="Old Gallery; Example Gallery ; New Gallery")
    tags = feature["tags"]
    monkeypatch.setattr(resolver, "geocode", lambda **kw: Observation(ok=True, result={"results": [locality()]}))
    def lookup(request):
        import re
        target = re.search(r'\(if:lrs_in\("([^"]+)",t\["alt_name"\]\)\)', request.ql)
        match = target and target[1] in [member.strip() for member in tags["alt_name"].split(";")]
        return {"elements": [feature] if match else []}
    ctx = RuntimeContext(extras={"osm_query_provider": SimpleNamespace(query=lookup)})
    for query, expected in ((QUALIFIED, True), ("Gallery, Rennes, France", False)):
        obs = resolver.resolve_scoped_poi(query, purpose="alias", country_code="FR", ctx=ctx)
        assert obs.ok is expected
        if expected:
            assert obs.result["results"][0]["matched_name"] == "Example Gallery"
        else:
            assert obs.error_code == "no_result"


@pytest.mark.parametrize("scope", [
    [], [locality(name="Rennes", level="country")],
    [locality(address="Rennes, Georgia, USA")],
    [locality(name="Paris", address="Paris, France")],
    [locality(), locality(lon=2.1)],
])
def test_unverified_or_nonlocal_scope_stops_before_overpass(monkeypatch, scope):
    result, requests = search(monkeypatch, scopes=scope, features=None)
    assert result.error_code == "missing_area" and not requests


@pytest.mark.parametrize(("features", "code"), [
    ([{"type": "node", "id": 995}], "no_result"),  # coverage witness only
    ([place(name="Example Gallery Café")], "no_result"),
    ([place(name="Example Gallery"), place(18, name="Example Gallery")], "ambiguous_place"),
    ([place(name="Example Gallery", boundary="administrative")], "no_result"),
    ([place(name="Example Gallery", place="state")], "no_result"),
    ([{**place(name="Example Gallery"), "lat": 50.1}], "no_result"),
])
def test_only_one_exact_local_poi_is_usable(monkeypatch, features, code):
    result, _ = search(monkeypatch, scopes=[locality()], features=features)
    assert not result.ok and result.error_code == code


def test_scope_and_overpass_failures_keep_backend_codes(monkeypatch):
    failure = Observation(ok=False, error="timeout", error_code="timeout", diagnostics={"provider": "opencage"})
    result, requests = search(monkeypatch, scopes=failure, features=None)
    assert result is failure and not requests
    error = resolver.osm.EngineUnavailableError("test net error", "tls_eof")
    result, requests = search(monkeypatch, scopes=[locality()], features=error)
    assert len(requests) == 1 and result.error_code == "tls_eof" and result.diagnostics["provider"] == "overpass"


def test_missing_scope_and_cancellation_make_no_requests(monkeypatch):
    monkeypatch.setattr(resolver, "geocode", lambda **kwargs: pytest.fail("should not send"))
    assert resolver.resolve_scoped_poi("Example Gallery", country_code="FR", ctx=None, purpose="").error_code == "missing_area"
    control = CallControl()
    control.cancelled.set()
    token = current_call.set(control)
    try:
        result = resolver.resolve_scoped_poi(QUALIFIED, country_code="FR", ctx=None, purpose="")
        assert result.error_code == "cancelled"
    finally:
        current_call.reset(token)
