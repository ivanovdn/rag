"""rag/quotes.py: a list-item quote gets the line that introduces its list.

All policy text here is synthetic, shaped like the real clause from trace
95b46ce7cbe5 (Risk Management 4.5) — never copied from policies/.
"""

from rag.quotes import SourceText, add_lead_ins, parse_sources, quote_lead_in
from rag.tools.search_policies import format_sources

STAFF = SourceText(
    doc_title="Sample Risk Policy", clause_number="4.5", clause="Staff",
    text="4.5. Staff: Staff are required to:\nfollow this Policy in daily work;\n"
         "be aware of and report incidents in their area;\nperform the assigned actions.",
)


# --- quote_lead_in ----------------------------------------------------------

def test_a_list_item_gets_its_lead_in():
    assert quote_lead_in(STAFF, "be aware of and report incidents in their area;") == "Staff are required to: …"


def test_the_item_right_after_the_lead_in_needs_no_ellipsis():
    assert quote_lead_in(STAFF, "follow this Policy in daily work;") == "Staff are required to:"


def test_a_quote_from_the_first_line_gets_none():
    assert quote_lead_in(STAFF, "4.5. Staff: Staff are required to:") == ""


def test_a_quote_that_already_carries_the_lead_in_gets_none():
    assert quote_lead_in(STAFF, "Staff are required to: … be aware of and report incidents in their area;") == ""


def test_a_paraphrased_quote_gets_none():
    assert quote_lead_in(STAFF, "staff must report incidents they notice") == ""


def test_a_very_short_quote_gets_none():
    assert quote_lead_in(STAFF, "follow this") == ""


def test_a_quote_without_its_trailing_punctuation_is_found():
    assert quote_lead_in(STAFF, "be aware of and report incidents in their area") == "Staff are required to: …"


def test_a_multi_line_quote_uses_its_first_line():
    q = "follow this Policy in daily work;\nbe aware of and report incidents in their area;"
    assert quote_lead_in(STAFF, q) == "Staff are required to:"


def test_text_without_a_colon_line_gets_none():
    src = SourceText("P", "1.1", "Scope", "1.1. Scope: This Policy covers laptops.\nIt also covers phones and tablets.")
    assert quote_lead_in(src, "It also covers phones and tablets.") == ""


def test_a_long_lead_in_is_cut_to_its_last_sentence():
    src = SourceText(
        "P", "6.1", "Contact Person",
        "6.1. Contact Person: The company names a contact. Whoever finds an incident tells them. Contact information:\n"
        "Service Desk: SOC\nemail: soc@example.com",
    )
    assert quote_lead_in(src, "email: soc@example.com") == "Contact information: …"


def test_a_nested_item_takes_the_nearest_lead_in():
    src = SourceText(
        "P", "5.3", "Process.",
        "5.3. Process. The process has these steps:\nAssessment. The assessment covers:\n"
        "Identification: finding the risks;\nTreatment: acting on them.",
    )
    assert quote_lead_in(src, "Identification: finding the risks;") == "The assessment covers:"


def test_matching_ignores_curly_apostrophes_and_spacing():
    src = SourceText("P", "2.1", "Duties", "2.1. Duties: Staff must:\nprotect the Company’s  data at all times;")
    assert quote_lead_in(src, "protect the Company's data at all times;") == "Staff must:"


# --- parse_sources ----------------------------------------------------------

def test_parse_sources_inverts_format_sources():
    results = [
        {"doc_title": "Policy A", "section": "Scope", "clause_number": "1.2", "clause": "Devices",
         "text": "1.2. Devices: Rules:\nfirst rule;\n\n| table | row |\nsecond rule."},
        {"doc_title": "Policy B", "section": "General", "clause_number": "", "clause": "", "text": "Plain text."},
    ]
    parsed = parse_sources(format_sources(results))
    assert parsed == {
        1: SourceText("Policy A", "1.2", "Devices", results[0]["text"]),
        2: SourceText("Policy B", "", "", "Plain text."),
    }


def test_parse_sources_of_nothing_is_empty():
    assert parse_sources("") == {}
    assert parse_sources(format_sources([])) == {}


# --- add_lead_ins -----------------------------------------------------------

def test_add_lead_ins_sets_lead_in_on_the_cited_source():
    sources = format_sources([{"doc_title": STAFF.doc_title, "section": "Roles", "clause_number": "4.5",
                               "clause": "Staff", "text": STAFF.text}])
    result = {"citations": [{"source_number": 1, "quote": "be aware of and report incidents in their area;"}]}
    assert add_lead_ins(result, sources)["citations"][0]["lead_in"] == "Staff are required to: …"


def test_a_quote_from_another_source_gets_no_lead_in():
    sources = format_sources([
        {"doc_title": "Other", "section": "S", "clause_number": "1.1", "clause": "X",
         "text": "1.1. X: Unrelated text:\nnothing here at all;"},
        {"doc_title": STAFF.doc_title, "section": "Roles", "clause_number": "4.5", "clause": "Staff", "text": STAFF.text},
    ])
    result = {"citations": [{"source_number": 1, "quote": "be aware of and report incidents in their area;"}]}
    assert "lead_in" not in add_lead_ins(result, sources)["citations"][0]


def test_add_lead_ins_tolerates_odd_source_numbers():
    sources = format_sources([{"doc_title": "P", "section": "S", "clause_number": "4.5", "clause": "Staff",
                               "text": STAFF.text}])
    quote = "be aware of and report incidents in their area;"
    result = {"citations": [
        {"source_number": "1", "quote": quote}, {"source_number": 0, "quote": quote},
        {"source_number": 9, "quote": quote}, {"source_number": None, "quote": quote},
        {"source_number": True, "quote": quote},
    ]}
    cits = add_lead_ins(result, sources)["citations"]
    assert cits[0]["lead_in"] == "Staff are required to: …"
    assert all("lead_in" not in c for c in cits[1:])


def test_add_lead_ins_leaves_malformed_results_alone():
    for result in ({}, {"citations": None}, {"citations": "x"}, {"citations": ["x", {"quote": 5}, {}]}):
        assert add_lead_ins(result, "=== RETRIEVED POLICY SOURCES ===") is result


# --- final-review fixes: when in doubt, no lead-in --------------------------
#
# Each shape below rendered verbatim text whose combination misrepresented the
# policy (a prohibition read as an exception, a permission read as a prohibition),
# garbled it, or crashed the answer path.

def test_an_item_after_a_nested_sublist_gets_no_lead_in():
    src = SourceText("P", "5.2", "Prohibited",
        "5.2. Prohibited: Staff must not:\nuse personal devices for Company data, except:\n"
        "when approved in writing by IT;\nin a declared emergency;\nstore customer data on removable media.")
    assert quote_lead_in(src, "store customer data on removable media.") == ""


def test_a_paragraph_after_a_closed_list_gets_no_lead_in():
    src = SourceText("P", "3.2", "Acceptable Use",
        "3.2. Acceptable Use: Users must not:\ninstall unapproved software;\nshare their credentials.\n"
        "Users may use personal email for occasional private messages.")
    assert quote_lead_in(src, "Users may use personal email for occasional private messages.") == ""


def test_a_table_row_is_never_a_lead_in():
    src = SourceText("P", "4.1", "Retention",
        "4.1. Retention: Records are kept as follows:\nRecord: Invoices | Period: 7 years | Note:\n"
        "Record: Contracts | Period: 10 years | Note: after expiry")
    assert quote_lead_in(src, "Record: Contracts | Period: 10 years | Note: after expiry") == ""


def test_a_leading_number_that_is_not_the_clause_number_is_kept():
    src = SourceText("P", "", "",
        "72 hours after a breach is confirmed, the DPO must:\nnotify the supervisory authority;\ninform affected clients.")
    assert quote_lead_in(src, "inform affected clients.") == "72 hours after a breach is confirmed, the DPO must: …"


def test_a_clause_name_is_stripped_only_as_a_whole_word():
    src = SourceText("P", "", "Staff", "Staffing levels must:\ncover every shift in full;\nbe reviewed every year.")
    assert quote_lead_in(src, "be reviewed every year.") == "Staffing levels must: …"


def test_an_item_found_under_two_lists_gets_no_lead_in():
    src = SourceText("P", "7.1", "Duties",
        "7.1. Duties: Employees must:\nreport incidents promptly;\nContractors must:\nreport incidents promptly;")
    assert quote_lead_in(src, "report incidents promptly;") == ""


def test_a_citation_naming_another_clause_gets_no_lead_in():
    sources = format_sources([{"doc_title": STAFF.doc_title, "section": "Roles", "clause_number": "4.5",
                               "clause": "Staff", "text": STAFF.text}])
    quote = "be aware of and report incidents in their area;"
    result = {"citations": [
        {"source_number": 1, "clause_number": "9.9", "quote": quote},
        {"source_number": 1, "doc_title": "Another Policy", "quote": quote},
        {"source_number": 1, "doc_title": "sample risk policy", "clause_number": "4.5", "quote": quote},
    ]}
    cits = add_lead_ins(result, sources)["citations"]
    assert "lead_in" not in cits[0] and "lead_in" not in cits[1]
    assert cits[2]["lead_in"] == "Staff are required to: …"  # title compared case- and space-insensitively


def test_add_lead_ins_survives_an_infinite_source_number():
    sources = format_sources([{"doc_title": "P", "section": "S", "clause_number": "4.5", "clause": "Staff",
                               "text": STAFF.text}])
    quote = "be aware of and report incidents in their area;"
    result = {"citations": [{"source_number": float("inf"), "quote": quote},
                            {"source_number": 1.0, "quote": quote},
                            {"source_number": "١", "quote": quote}]}
    assert all("lead_in" not in c for c in add_lead_ins(result, sources)["citations"])


def test_a_model_written_lead_in_is_dropped():
    sources = format_sources([{"doc_title": "P", "section": "S", "clause_number": "4.5", "clause": "Staff",
                               "text": STAFF.text}])
    invented = "Invented text the policy never says:"
    result = {"citations": [
        {"source_number": 1, "quote": "a paraphrase that matches nothing at all", "lead_in": invented},
        {"source_number": 1, "lead_in": invented},
        {"source_number": None, "quote": "be aware of and report incidents in their area;", "lead_in": invented},
    ]}
    assert all("lead_in" not in c for c in add_lead_ins(result, sources)["citations"])
