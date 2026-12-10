from channels.teams.utils import html_to_text, safe_get_nested, strip_html


def test_safe_get_nested_returns_value():
    data = {"a": {"b": {"c": 42}}}
    assert safe_get_nested(data, "a", "b", "c") == 42


def test_safe_get_nested_missing_key_returns_default():
    data = {"a": {"b": {}}}
    assert safe_get_nested(data, "a", "b", "c") == ""
    assert safe_get_nested(data, "a", "x", "c", default="NA") == "NA"


def test_safe_get_nested_non_dict_intermediate_returns_default():
    data = {"a": "not-a-dict"}
    assert safe_get_nested(data, "a", "b", default=None) is None


def test_strip_html_removes_tags_and_collapses_whitespace():
    assert strip_html("<p>Hello   <b>world</b></p>") == "Hello world"


def test_strip_html_decodes_entities():
    assert strip_html("Tom &amp; Jerry &lt;3") == "Tom & Jerry <3"


def test_strip_html_empty_input():
    assert strip_html("") == ""


def test_html_to_text_unescapes_entities_and_keeps_line_breaks():
    html = (
        '<p><b>📄 Acceptable Use Policy</b><br><b>Section:</b> Software &amp; Licences</p>\n'
        '<p><i>"Only IT may install &quot;approved&quot; software."</i></p><hr>'
        "<p>Second</p>"
    )
    assert html_to_text(html) == (
        "📄 Acceptable Use Policy\n"
        "Section: Software & Licences\n"
        '"Only IT may install "approved" software."\n'
        "Second"
    )


def test_html_to_text_of_nothing_is_empty():
    assert html_to_text("") == ""


def test_html_to_text_keeps_a_bare_less_than_sign():
    """The renderer does not HTML-escape, so a quote with a comparison reaches
    html_to_text raw. Teams shows `< 5` as text (it is not a tag); stripping
    from `<` to the next `>` would delete words and can invert the clause."""
    html = "<p><i>\"Records held < 5 years must be kept; those > 7 years destroyed.\"</i></p>"
    assert html_to_text(html) == '"Records held < 5 years must be kept; those > 7 years destroyed."'


def test_html_to_text_keeps_a_links_address_beside_its_text():
    """The Phoenix output column is the record of what a user was sent; for a
    policy-list reply the link's address is the point of the reply."""
    html = '<p>All company policies are published on the <a href="https://example.test/p?a=1&amp;b=2">policies page</a>.</p>'
    assert html_to_text(html) == "All company policies are published on the policies page (https://example.test/p?a=1&b=2)."
