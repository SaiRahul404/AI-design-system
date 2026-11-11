from vectorstore import acl_filter, point_id


def _conditions(flt):
    return {c.key: c.match for c in flt.must}


def test_acl_filter_shape():
    flt = acl_filter("t1", ["hr"])
    conds = _conditions(flt)
    assert conds["tenant_id"].value == "t1"
    assert sorted(conds["roles"].any) == ["everyone", "hr"]
    assert "source_id" not in conds


def test_acl_filter_sources():
    conds = _conditions(acl_filter("t1", ["hr"], source_ids=["s1", "s2"]))
    assert conds["source_id"].any == ["s1", "s2"]


def test_acl_filter_not_enforced_keeps_tenant():
    conds = _conditions(acl_filter("t1", ["hr"], enforce=False))
    assert conds["tenant_id"].value == "t1"
    assert "roles" not in conds


def test_acl_filter_empty_roles_still_restricts():
    conds = _conditions(acl_filter("t1", []))
    assert conds["roles"].any == ["everyone"]


def test_point_id_deterministic():
    assert point_id("abc") == point_id("abc")
    assert point_id("abc") != point_id("abd")
    assert len(point_id("abc")) == 36
