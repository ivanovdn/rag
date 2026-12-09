"""Topic groups and display names for the policy-list replies.

The groups are a draft for the owner or Compliance to review
(docs/superpowers/specs/2026-12-09-policy-list-design.md). Each entry is a policy
file name -- the .docx stem in policies/ -- and
tests/docs/test_policy_catalog_corpus.py fails when a policy file is added
without an entry, or an entry is left without its file.

Stored titles are matched case-insensitively, because ingest stores
`stem.replace("_", " ").title()`: "(AI)" arrives as "(Ai)", "and" as "And". The
catalog's spelling is the one shown. A stored title the catalog does not know
is still listed, under OTHER_GROUP, so a policy is never dropped from the
overview because nobody filed it.
"""

import logging
import re
from collections.abc import Iterable

logger = logging.getLogger(__name__)

POLICY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Using devices, information and AI", (
        "Acceptable Use Policy [Internal]",
        "Artificial Intelligence (AI) Usage Policy [Internal]",
        "Clear Desk and Clear Screen Policy [Internal]",
        "Disposal and Destruction Policy [Internal]",
        "Document Management Procedure [Internal]",
        "Information Classification Policy [Internal]",
        "Information Transfer Policy [Internal]",
        "Mobile Device and Teleworking Policy [Internal]",
        "Physical Security and Visitors Policy [Internal]",
    )),
    ("IT and security", (
        "Access Management Policy [Internal]",
        "Asset Control Policy [Internal]",
        "Backup Policy [Internal]",
        "Change Management Policy [Internal]",
        "Default Workstation Configuration Standard [Internal]",
        "Encryption Policy [Internal]",
        "External Host Access Policy [Internal]",
        "Information Security and Privacy Policy [Internal]",
        "Logging and Monitoring Policy [Internal]",
        "Open Source (FOSS) Usage Policy [Internal]",
        "Password Policy [Internal]",
        "Patch Management Policy [Internal]",
        "Secure Development Policy [Internal]",
        "Threat Intelligence Policy [Internal]",
        "Vulnerability Management Policy [Internal]",
    )),
    ("Personal data and privacy", (
        "Anonymization and Pseudonymization Policy [Internal]",
        "Data Breach Response and Notification Procedure [Internal]",
        "Data Retention Policy [Internal]",
        "Data Subject Access Request (DSAR) Policy [Internal]",
        "General Personal Data Protection Policy [Internal]",
        "HIPAA Compliance Policy [Internal]",
        "Personal Data Deletion Policy [Internal]",
        "Privacy Notice for Team Members [Internal]",
    )),
    ("Ethics, conduct and reporting concerns", (
        "Anti-Bribery and Anti-Corruption Policy [Internal]",
        "Background Check Policy [Internal]",
        "Code of Ethics & Conduct [Public]",
        "Fraud Response Plan [Internal]",
        "Sanctions and High-Risk Jurisdictions Policy [Internal]",
        "Whistleblowing Policy [Internal]",
    )),
    ("Incidents, risk and business continuity", (
        "Business Continuity and Disaster Recovery (BCDR) Plan [Internal]",
        "Incident Response Policy [Internal]",
        "Risk Management Policy [Internal]",
    )),
    ("People, roles and training", (
        "Awareness and Training Policy [Internal]",
        "Organization Roles and Areas of Responsibility [Internal]",
        "Resource Management and Sustainability Policy [Internal]",
    )),
    ("Quality, audits, clients and suppliers", (
        "Client Satisfaction Survey Procedure [Internal]",
        "Corrective Action Procedure [Internal]",
        "Customer Grading Procedure [Internal]",
        "Internal Audit Procedure [Internal]",
        "Management System Review Procedure [Internal]",
        "Quality Policy [Internal]",
        "Quarterly Retrospective Procedure [Internal]",
        "Supplier & Client Management and Evaluation Policy [Internal]",
    )),
)

OTHER_GROUP = "Other policies"

# A trailing "[Internal]" / "[Public]" access tag: part of the file name, not the
# policy's name.
_TAG = re.compile(r"\s*\[[^\]]*\]\s*$")

# Unknown titles already logged, by match key -- once per process is enough to
# notice; every overview would otherwise repeat it.
_reported_unknown: set[str] = set()


def _key(title: str) -> str:
    return title.replace("_", " ").casefold()


_CATALOG: dict[str, str] = {_key(entry): entry for _, members in POLICY_GROUPS for entry in members}


def _without_tag(title: str) -> str:
    return _TAG.sub("", title)


def display_name(title: str) -> str:
    """The name to show for a stored title.

    The catalog's spelling when the title matches an entry, otherwise the title
    as stored; without its trailing [tag] either way.
    """
    return _without_tag(_CATALOG.get(_key(title), title))


def group_titles(titles: Iterable[str]) -> list[tuple[str, list[str]]]:
    """Group stored titles by POLICY_GROUPS, for the "all policies" reply.

    Groups, and the names inside them, come in catalog order; a group with no
    title present is left out. Titles the catalog does not know come last,
    sorted, under OTHER_GROUP -- each logged once per process. A title is listed
    once, whatever its case.
    """
    present: dict[str, str] = {}
    for title in titles:
        present.setdefault(_key(title), title)

    groups = []
    for group, members in POLICY_GROUPS:
        names = [_without_tag(entry) for entry in members if _key(entry) in present]
        if names:
            groups.append((group, names))

    unknown = [title for key, title in present.items() if key not in _CATALOG]
    for title in unknown:
        if _key(title) not in _reported_unknown:
            _reported_unknown.add(_key(title))
            logger.warning(
                "Policy title %r is not in rag/policy_catalog.py; listed under %r",
                title, OTHER_GROUP,
            )
    if unknown:
        groups.append((OTHER_GROUP, sorted((_without_tag(t) for t in unknown), key=str.casefold)))
    return groups
