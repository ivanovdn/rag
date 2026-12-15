import pytest

from rag.policy_catalog import POLICY_GROUPS
from tests._corpus import policy_docx_files

_DOCX = policy_docx_files()
pytestmark = [
    pytest.mark.corpus,
    pytest.mark.skipif(not _DOCX, reason="policy corpus not present (gitignored/local-only)"),
]


def test_every_policy_file_has_a_catalog_entry_and_every_entry_a_file():
    files = {p.stem.casefold() for p in _DOCX}
    catalog = {s.casefold() for _, members in POLICY_GROUPS for s in members}
    assert sorted(files - catalog) == [], "add these to rag/policy_catalog.py"
    assert sorted(catalog - files) == [], "these catalog entries have no policy file"
