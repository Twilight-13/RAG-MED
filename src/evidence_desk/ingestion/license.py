"""Strict XML-level Creative Commons license verification for JATS articles."""

import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence

from evidence_desk.ingestion.models import LicenseInfo
from evidence_desk.ingestion.xml_utils import get_xlink_href, iter_by_name, local_name

_CC_BY_URL_RE = re.compile(
    r"^https?://(?:www\.)?creativecommons\.org/licenses/by/"
    r"(?:\d+\.\d+(?:/[a-z]{2,})?)/?(?:deed\.[a-z]+|legalcode(?:\.[a-z]+)?)?/?$",
    re.IGNORECASE,
)
_CC0_URL_RE = re.compile(
    r"^https?://(?:www\.)?creativecommons\.org/publicdomain/zero/"
    r"\d+\.\d+/?(?:deed\.[a-z]+|legalcode(?:\.[a-z]+)?)?/?$",
    re.IGNORECASE,
)
_ANY_CC_URL_RE = re.compile(
    r"https?://(?:www\.)?creativecommons\.org/[^\s<>\"')]+",
    re.IGNORECASE,
)
_DISALLOWED_CC_TEXT_RE = re.compile(
    r"\bCC[\s_-]*BY[\s_-]*(?:NC|ND|SA)(?:[\s_-]*(?:NC|ND|SA))*\b",
    re.IGNORECASE,
)
_DISALLOWED_ATTR_RE = re.compile(
    r"(?:by-nc|by-nd|by-sa|nc-nd|nc-sa|noncommercial|non-commercial|noderivatives|sharealike)",
    re.IGNORECASE,
)


def _classify_cc_url(url: str) -> str | None:
    cleaned = url.strip().rstrip(".,;")
    if _CC_BY_URL_RE.match(cleaned):
        return "CC BY"
    if _CC0_URL_RE.match(cleaned):
        return "CC0"
    if "creativecommons.org" in cleaned.lower():
        return "DISALLOWED"
    return None


def _collect_license_urls(permissions: ET.Element) -> list[str]:
    urls: list[str] = []

    for elem in permissions.iter():
        local = local_name(elem.tag)
        if local in {"license", "ext-link"}:
            href = get_xlink_href(elem)
            if href:
                urls.append(href)
        if local == "license_ref" and elem.text and elem.text.strip():
            urls.append(elem.text.strip())
        if local == "ext-link" and elem.text and "creativecommons.org" in elem.text.lower():
            urls.extend(_ANY_CC_URL_RE.findall(elem.text))

    for lic_p in iter_by_name(permissions, "license-p"):
        full_text = "".join(lic_p.itertext())
        urls.extend(_ANY_CC_URL_RE.findall(full_text))

    deduped: list[str] = []
    for url in urls:
        cleaned = url.strip().rstrip(".,;")
        if cleaned and cleaned not in deduped:
            deduped.append(cleaned)
    return deduped


def _has_disallowed_license_markers(permissions: ET.Element) -> bool:
    for lic in iter_by_name(permissions, "license"):
        lic_type = lic.attrib.get("license-type", "")
        if _DISALLOWED_ATTR_RE.search(lic_type):
            return True
    for lic_p in iter_by_name(permissions, "license-p"):
        text = " ".join("".join(lic_p.itertext()).split())
        if _DISALLOWED_CC_TEXT_RE.search(text):
            return True
    return False


def extract_verified_license(
    article_elem: ET.Element,
    allowlist: Sequence[str] = ("CC BY", "CC0"),
) -> LicenseInfo | None:
    """Verify and return the article's CC BY or CC0 license from XML permissions.

    Returns None when licensing is absent, ambiguous, disallowed (NC/ND/SA),
    or not present in the configured allow-list.
    """
    allowed_set = {item.strip().upper() for item in allowlist}
    permissions_nodes = iter_by_name(article_elem, "permissions")
    if not permissions_nodes:
        return None

    permissions = permissions_nodes[0]
    for node in permissions_nodes:
        if any(local_name(child.tag) == "license" for child in node):
            permissions = node
            break

    if _has_disallowed_license_markers(permissions):
        return None

    candidate_urls = _collect_license_urls(permissions)
    if not candidate_urls:
        return None

    matched: list[LicenseInfo] = []
    for url in candidate_urls:
        classified = _classify_cc_url(url)
        if classified == "DISALLOWED":
            return None
        if classified is not None:
            matched.append(LicenseInfo(type=classified, url=url))

    if not matched:
        return None

    distinct_types = {item.type for item in matched}
    if len(distinct_types) != 1:
        return None

    chosen = matched[0]
    if chosen.type not in allowed_set:
        return None
    return chosen
