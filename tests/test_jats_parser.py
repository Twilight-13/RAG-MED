"""Unit tests for JATS XML parsing, license verification, and artifact dropping."""

import logging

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
        <sec>
          <title>Supplementary Information</title>
          <p>The online version contains supplementary material available at 10.1000/supp.</p>
        </sec>
      </abstract>
    </article-meta>
  </front>
  <body>
    <sec id="s1">
      <title>Introduction</title>
      <p>
        Clean inline text with <italic>emphasis</italic> and bracket citation
        [<xref ref-type="bibr" rid="r1">1</xref>, <xref ref-type="bibr" rid="r2">2</xref>],
        superscript range<sup><xref ref-type="bibr" rid="r3">108</xref>–<xref
        ref-type="bibr" rid="r4">115</xref></sup>,
        and Fig. <xref ref-type="fig" rid="f1">1</xref> plus Table
        <xref ref-type="table" rid="t1">2</xref>.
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
    <sec id="b1"><title>Acknowledgements</title><p>Thank you.</p></sec>
    <sec id="b2"><title>Funding</title><p>Grant 123.</p></sec>
    <sec id="b3">
      <title>Declarations</title>
      <sec><title>Competing interests</title><p>None.</p></sec>
      <sec><title>Ethics approval</title><p>Approved.</p></sec>
    </sec>
    <sec id="b4"><title>Author contributions</title><p>JR wrote draft.</p></sec>
    <sec id="b5"><title>Data availability</title><p>Upon request.</p></sec>
    <sec id="b6"><title>Abbreviations</title><p>PD: synthetic disease.</p></sec>
    <sec id="b7"><title>Publisher’s note</title><p>Neutral note.</p></sec>
    <sec id="b8">
      <title>Online Resource</title>
      <p>The online version contains supplementary material available at 10.1000/ext.</p>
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

_JATS_HEADING_ORDER = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:ali="http://www.niso.org/schemas/ali/1.0/">
  <front>
    <article-meta>
      <article-id pub-id-type="pmcid">PMC9000003</article-id>
      <title-group><article-title>Sibling Paragraph Attribution Test</article-title></title-group>
      <permissions>
        <license><ali:license_ref>https://creativecommons.org/licenses/by/4.0/</ali:license_ref></license>
      </permissions>
    </article-meta>
  </front>
  <body>
    <sec>
      <title>A</title>
      <p>p1</p>
      <sec>
        <title>B</title>
        <p>p2</p>
      </sec>
      <p>p3</p>
    </sec>
  </body>
</article>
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


def test_parse_cc_by_namespaced_drops_citations_boilerplate_and_artifacts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="evidence_desk"):
        result = parse_jats_xml(_JATS_NS_FULL_CC_BY)

    assert result.skip_reason is None
    assert result.subjects == ("Systematic Review",)
    assert result.dropped_boilerplate_sections == 10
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
    assert rec.dropped_boilerplate_sections == 10

    headings = [sec.heading for sec in rec.sections]
    assert headings == ["Abstract > Background", "Introduction", "Introduction > Subcohort"]
    intro_text = rec.sections[1].text
    assert (
        intro_text == "Clean inline text with emphasis and bracket citation, superscript range, "
        "and Fig. 1 plus Table 2."
    )
    joined_text = "\n".join(sec.text for sec in rec.sections)
    assert "- First bullet item" in joined_text
    assert "Nested list: Item A? Item B." in joined_text
    assert "FIG_SECRET_SHOULD_BE_DROPPED" not in joined_text
    assert "TABLE_CAPTION_DROPPED" not in joined_text
    assert "TABLE_CELL_DROPPED" not in joined_text
    assert "REF_ENTRY_SHOULD_BE_DROPPED" not in joined_text
    assert "RAW_TEX_DROPPED" not in joined_text
    assert "SVG_GLYPH_DROPPED" not in joined_text
    assert "Thank you." not in joined_text
    assert "Grant 123." not in joined_text
    assert "<italic>" not in joined_text
    assert any("Dropped boilerplate sections" in msg for msg in caplog.messages)


def test_trailing_sibling_paragraph_attributed_to_outer_heading_in_order() -> None:
    result = parse_jats_xml(_JATS_HEADING_ORDER)
    assert result.record is not None
    assert [(sec.heading, sec.text) for sec in result.record.sections] == [
        ("A", "p1"),
        ("A > B", "p2"),
        ("A", "p3"),
    ]


def test_citation_removal_preserves_non_bibr_brackets_and_fig_table_xrefs() -> None:
    xml_doc = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:ali="http://www.niso.org/schemas/ali/1.0/">
  <front>
    <article-meta>
      <article-id pub-id-type="pmcid">PMC9000010</article-id>
      <title-group><article-title>Citation Edge Cases</article-title></title-group>
      <permissions>
        <license><ali:license_ref>https://creativecommons.org/licenses/by/4.0/</ali:license_ref></license>
      </permissions>
    </article-meta>
  </front>
  <body>
    <sec>
      <title>Results</title>
      <p>
        Effect size [0.5–1.2] in cohort (n = 10) matched baseline<xref ref-type="bibr">1</xref>
        [<xref ref-type="bibr">2</xref>–<xref ref-type="bibr">5</xref>]
        (see Table <xref ref-type="table">1</xref>).
      </p>
    </sec>
  </body>
</article>"""
    result = parse_jats_xml(xml_doc)
    assert result.record is not None
    assert (
        result.record.sections[0].text
        == "Effect size [0.5–1.2] in cohort (n = 10) matched baseline (see Table 1)."
    )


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
