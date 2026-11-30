"""Shared namespace-agnostic XML traversal helpers for JATS documents."""

import xml.etree.ElementTree as ET


def local_name(tag: str) -> str:
    """Return the local XML tag or attribute name without namespace URI."""
    return tag.rsplit("}", 1)[-1]


def find_child(parent: ET.Element | None, name: str) -> ET.Element | None:
    """Return the first direct child matching the local tag name."""
    if parent is None:
        return None
    for child in parent:
        if local_name(child.tag) == name:
            return child
    return None


def find_children(parent: ET.Element | None, name: str) -> list[ET.Element]:
    """Return all direct children matching the local tag name."""
    if parent is None:
        return []
    return [child for child in parent if local_name(child.tag) == name]


def iter_by_name(root: ET.Element | None, name: str) -> list[ET.Element]:
    """Return all elements under root (including root) matching local tag name."""
    if root is None:
        return []
    return [elem for elem in root.iter() if local_name(elem.tag) == name]


def find_first_descendant(root: ET.Element | None, name: str) -> ET.Element | None:
    """Return the first descendant under root matching local tag name."""
    if root is None:
        return None
    for elem in root.iter():
        if local_name(elem.tag) == name:
            return elem
    return None


def get_xlink_href(elem: ET.Element) -> str | None:
    """Extract an href or xlink:href attribute value regardless of namespace."""
    for attr_name, attr_val in elem.attrib.items():
        if local_name(attr_name) == "href" and attr_val.strip():
            return attr_val.strip()
    return None
