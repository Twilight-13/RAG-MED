"""Unit tests for JATS XML parsing, license verification, and artifact dropping."""

import pytest

from evidence_desk.ingestion.jats_parser import parse_jats_xml

_JATS_NS_FULL_CC_BY = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns="https://jats.nlm.nih.gov/ns/archiving/1.4/"
         xmlns:xlink="http://www.w3.org/1999/xlink"
         xmlns:ali="http://www.niso.org/schemas/ali/1.0/"
         article-type="review-article"
         dtd-version="1.4">
  <front>
    <journal-meta>
      <journal-title-group>
        <journal-title>Synthetic Journal of Neurology</journal-title>
      </journal-title-group>
    </journal-meta>
    <article-meta>
      <article-id pub-id-type="pmcid">PMC9000001</article-id>
      <article-id pub-id-type="pmid">12345678</article-id>
      <article-id pub-id-type="doi">10.1000/syn.2025.001</article-id>
      <article-categories>
        <subj-group subj-group-type="heading">
          <subject>Systematic Review</subject>
        </subj-group>
      </article-categories>
      <title-group>
        <article-title>
          Alpha-synuclein <italic>biomarkers</italic> in synthetic cohorts
        </article-title>
      </title-group>
      <contrib-group>
        <contrib contrib-type="author">
          <name><surname>Roe</surname><given-names>Jane</given-names></name>
        </contrib>
        <contrib contrib-type="author">
          <collab>Synthetic Research Group</collab>
        </contrib>
      </contrib-group>
      <pub-date pub-type="ppub"><year>2024</year></pub-date>
      <pub-date pub-type="epub"><year>2025</year></pub-date>
      <permissions>
        <copyright-statement>Copyright 2025 Authors.</copyright-statement>
        <license license-type="open-access">
          <ali:license_ref>https://creativecommons.org/licenses/by/4.0/</ali:license_ref>
          <license-p>Distributed under CC BY 4.0.</license-p>
        </license>
      </permissions>
      <abstract>
        <sec>
          <title>Background</title>
          <p>Synthetic <bold>summary</bold> paragraph.</p>
        </sec>
      </abstract>
    </article-meta>
  </front>
  <body>
    <sec id="s1">
      <title>Introduction</title>
      <p>
        Clean inline text with <italic>emphasis</italic> and citation
        [<xref ref-type="bibr" rid="r1">1</xref>].
      </p>
      <fig id="f1">
        <caption><p>FIG_SECRET_SHOULD_BE_DROPPED</p></caption>
      </fig>
      <table-wrap id="t1">
        <caption><p>TABLE_CAPTION_DROPPED</p></caption>
        <table><tbody><tr><td>TABLE_CELL_DROPPED</td></tr></tbody></table>
      </table-wrap>
      <sec id="s1_1">
        <title>Subcohort</title>
        <p>
          Key points:<tex-math>RAW_TEX_DROPPED</tex-math>
          <private-char name="DOUBLE_BOND">
            <glyph-data format="SVG">&lt;svg&gt;SVG_GLYPH_DROPPED&lt;/svg&gt;</glyph-data>
          </private-char>
        </p>
        <list list-type="bullet">
          <list-item><p>First bullet item</p></list-item>
          <list-item><p>Second bullet item</p></list-item>
        </list>
        <p>Nested list:<list><list-item><p>Item A?</p><p>Item B.</p></list-item></list></p>
      </sec>
    </sec>
  </body>
  <back>
    <ref-list>
      <title>References</title>
      <ref id="r1"><mixed-citation>REF_ENTRY_SHOULD_BE_DROPPED</mixed-citation></ref>
    </ref-list>
  </back>
</article>
"""

_JATS_CC0_WRAPPED = """<?xml version="1.0" encoding="UTF-8"?>
<pmc-articleset>
  <article xmlns:xlink="http://www.w3.org/1999/xlink" article-type="research-article">
    <front>
      <article-meta>
        <article-id pub-id-type="pmc">9000002</article-id>
        <title-group>
          <article-title>Minimal CC0 Synthetic Paper</article-title>
        </title-group>
        <permissions>
          <license license-type="open-access" xlink:href="https://creativecommons.org/publicdomain/zero/1.0/">
            <license-p>Public domain dedication.</license-p>
          </license>
        </permissions>
      </article-meta>
    </front>
    <body>
      <p>Direct body paragraph without section wrappers or optional metadata.</p>
    </body>
  </article>
</pmc-articleset>
"""


def _make_license_article(permissions_xml: str, include_body: bool = True) -> str:
    body = "<body><sec><title>Intro</title><p>Valid prose.</p></sec></body>" if include_body else ""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:ali="http://www.niso.org/schemas/ali/1.0/">
  <front>
    <article-meta>
      <article-id pub-id-type="pmcid">PMC9000099</article-id>
      <title-group><article-title>License Test Article</article-title></title-group>
      {permissions_xml}
    </article-meta>
  </front>
  {body}
</article>
"""


def test_parse_cc_by_namespaced_and_drops_refs_figs_tables() -> None:
    result = parse_jats_xml(_JATS_NS_FULL_CC_BY)
    assert result.skip_reason is None
    assert result.subjects == ("Systematic Review",)
    rec = result.record
    assert rec is not None
    assert rec.pmcid == "PMC9000001"
    assert rec.pmid == "12345678"
    assert rec.doi == "10.1000/syn.2025.001"
    assert rec.title == "Alpha-synuclein biomarkers in synthetic cohorts"
    assert rec.authors == ["Jane Roe", "Synthetic Research Group"]
    assert rec.journal == "Synthetic Journal of Neurology"
    assert rec.year == 2025
    assert rec.article_type == "review-article"
    assert rec.license.type == "CC BY"
    assert rec.license.url == "https://creativecommons.org/licenses/by/4.0/"
    assert rec.article_url == "https://pmc.ncbi.nlm.nih.gov/articles/PMC9000001/"

    headings = [sec.heading for sec in rec.sections]
    assert headings == ["Abstract > Background", "Introduction", "Introduction > Subcohort"]
    joined_text = "\n".join(sec.text for sec in rec.sections)
    assert "Clean inline text with emphasis and citation [1]." in joined_text
    assert "- First bullet item" in joined_text
    assert "Nested list: Item A? Item B." in joined_text
    assert "FIG_SECRET_SHOULD_BE_DROPPED" not in joined_text
    assert "TABLE_CAPTION_DROPPED" not in joined_text
    assert "TABLE_CELL_DROPPED" not in joined_text
    assert "REF_ENTRY_SHOULD_BE_DROPPED" not in joined_text
    assert "RAW_TEX_DROPPED" not in joined_text
    assert "SVG_GLYPH_DROPPED" not in joined_text
    assert "<svg>" not in joined_text
    assert "<italic>" not in joined_text


def test_parse_cc0_and_missing_optional_fields() -> None:
    result = parse_jats_xml(_JATS_CC0_WRAPPED)
    assert result.skip_reason is None
    rec = result.record
    assert rec is not None
    assert rec.pmcid == "PMC9000002"
    assert rec.pmid is None
    assert rec.doi is None
    assert rec.authors == []
    assert rec.journal is None
    assert rec.year is None
    assert rec.license.type == "CC0"
    assert rec.license.url == "https://creativecommons.org/publicdomain/zero/1.0/"
    assert len(rec.sections) == 1
    assert rec.sections[0].heading == "Body"
    assert (
        rec.sections[0].text
        == "Direct body paragraph without section wrappers or optional metadata."
    )


@pytest.mark.parametrize(
    "permissions_xml",
    [
        "",
        (
            "<permissions><license license-type='open-access'>"
            "<license-p>Open access terms.</license-p></license></permissions>"
        ),
        (
            "<permissions><license><ali:license_ref>"
            "https://creativecommons.org/licenses/by-nc/4.0/"
            "</ali:license_ref></license></permissions>"
        ),
        (
            "<permissions><license><ali:license_ref>"
            "https://creativecommons.org/licenses/by-nd/4.0/"
            "</ali:license_ref></license></permissions>"
        ),
        (
            "<permissions><license><ali:license_ref>"
            "https://creativecommons.org/licenses/by-sa/4.0/"
            "</ali:license_ref></license></permissions>"
        ),
        (
            "<permissions><license><ali:license_ref>"
            "https://creativecommons.org/licenses/by-nc-nd/4.0/"
            "</ali:license_ref></license></permissions>"
        ),
        (
            "<permissions><license><ali:license_ref>"
            "https://creativecommons.org/licenses/by-nc-sa/4.0/"
            "</ali:license_ref></license></permissions>"
        ),
        (
            "<permissions>"
            "<license><ali:license_ref>"
            "https://creativecommons.org/licenses/by/4.0/"
            "</ali:license_ref></license>"
            "<license><ali:license_ref>"
            "https://creativecommons.org/licenses/by-nc/4.0/"
            "</ali:license_ref></license>"
            "</permissions>"
        ),
        (
            "<permissions><license license-type='cc-by-nc'>"
            "<license-p>CC BY-NC</license-p></license></permissions>"
        ),
    ],
)
def test_rejects_disallowed_or_unclear_licenses(permissions_xml: str) -> None:
    xml_doc = _make_license_article(permissions_xml)
    result = parse_jats_xml(xml_doc)
    assert result.record is None
    assert result.skip_reason == "license_rejected"


def test_skips_missing_body_missing_title_and_invalid_xml() -> None:
    no_body = _make_license_article(
        "<permissions><license><ali:license_ref>https://creativecommons.org/licenses/by/4.0/</ali:license_ref></license></permissions>",
        include_body=False,
    )
    res_no_body = parse_jats_xml(no_body)
    assert res_no_body.record is None
    assert res_no_body.skip_reason == "missing_body"

    no_title = """<article xmlns:ali="http://www.niso.org/schemas/ali/1.0/">
    <front><article-meta><article-id pub-id-type="pmcid">PMC9</article-id>
    <permissions><license><ali:license_ref>https://creativecommons.org/licenses/by/4.0/</ali:license_ref></license></permissions>
    </article-meta></front><body><p>Text</p></body></article>"""
    res_no_title = parse_jats_xml(no_title)
    assert res_no_title.record is None
    assert res_no_title.skip_reason == "missing_title"

    res_bad = parse_jats_xml("<not-closed>")
    assert res_bad.record is None
    assert res_bad.skip_reason == "invalid_xml"
