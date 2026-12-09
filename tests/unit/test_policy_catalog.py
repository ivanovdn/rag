import logging

import rag.policy_catalog as pc
from rag.policy_catalog import OTHER_GROUP, POLICY_GROUPS, display_name, group_titles


def test_display_name_uses_the_catalog_casing_without_the_tag():
    assert display_name("Artificial Intelligence (Ai) Usage Policy [Internal]") == "Artificial Intelligence (AI) Usage Policy"
    assert display_name("Code Of Ethics & Conduct [Public]") == "Code of Ethics & Conduct"


def test_display_name_of_an_unknown_title_drops_only_the_tag():
    assert display_name("Travel Policy [Internal]") == "Travel Policy"
    assert display_name("Travel Policy") == "Travel Policy"


def test_groups_follow_catalog_order_and_absent_groups_are_left_out():
    titles = ["Password Policy [Internal]", "Code Of Ethics & Conduct [Public]", "Backup Policy [Internal]"]
    assert group_titles(titles) == [
        ("IT and security", ["Backup Policy", "Password Policy"]),
        ("Ethics, conduct and reporting concerns", ["Code of Ethics & Conduct"]),
    ]


def test_an_unknown_title_is_listed_under_other_policies_and_logged_once(monkeypatch, caplog):
    monkeypatch.setattr(pc, "_reported_unknown", set())
    with caplog.at_level(logging.WARNING, logger="rag.policy_catalog"):
        group_titles(["Travel Policy [Internal]"])
        groups = group_titles(["Travel Policy [Internal]", "Backup Policy [Internal]"])
    assert groups == [("IT and security", ["Backup Policy"]), (OTHER_GROUP, ["Travel Policy"])]
    assert sum("Travel Policy" in r.getMessage() for r in caplog.records) == 1


def test_a_title_is_listed_once_whatever_its_case():
    assert group_titles(["Backup Policy [Internal]", "backup policy [internal]"]) == [("IT and security", ["Backup Policy"])]


def test_no_titles_give_no_groups():
    assert group_titles([]) == []


def test_the_catalog_lists_each_policy_once_and_has_no_empty_group():
    keys = [s.casefold() for _, members in POLICY_GROUPS for s in members]
    assert len(keys) == len(set(keys))
    assert all(members for _, members in POLICY_GROUPS)
