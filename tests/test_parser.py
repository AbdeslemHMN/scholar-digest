from pathlib import Path

from scholar_digest.parser import PaperItem, parse_alert

MOCK_SCHOLAR_EML = """\
Delivered-To: researcher@example.com
From: Google Scholar Alerts <scholaralerts-noreply@google.com>
To: researcher@example.com
Subject: "large language models" - new results
MIME-Version: 1.0
Content-Type: multipart/alternative; boundary="000000000000a1b2c30612345678"

--000000000000a1b2c30612345678
Content-Type: text/plain; charset="UTF-8"

[PDF] Efficient Local Reasoning with Small Language Models
A Smith, B Jones - arXiv preprint arXiv:2601.12345, 2026
We introduce a lightweight distillation method enabling 3B parameter language
models to perform structured scientific extraction on consumer CPUs.
https://scholar.google.com/scholar_url?url=https://arxiv.org/abs/2601.12345&hl=en&sa=X&d=12345

Memory-Aware Context Compression for Academic PDFs
C Lee, D Patel - Journal of Machine Learning Systems, 2026
Extracting structured insights from long research papers under strict 4K token
budgets remains challenging...
https://example.org/papers/memory-aware-compression

Cancel alert: https://scholar.google.com/scholar_alerts?view_op=cancel_alert_options

--000000000000a1b2c30612345678
Content-Type: text/html; charset="UTF-8"
Content-Transfer-Encoding: quoted-printable

<!DOCTYPE html>
<html>
  <body>
    <div style=3D"font-family:arial,sans-serif">
      <h3 style=3D"font-weight:normal;margin:0;font-size:17px;line-height:2=
0px;">
        <span style=3D"font-size:12px;font-weight:bold;color:#1a0dab">[PDF]=
</span>
        <a href=3D"https://scholar.google.com/scholar_url?url=3Dhttps://arx=
iv.org/abs/2601.12345&amp;hl=3Den&amp;sa=3DX&amp;d=3D12345" class=3D"gse_al=
rt_title" style=3D"font-size:17px;color:#1a0dab;line-height:22px">
          Efficient Local Reasoning with Small Language Models
        </a>
      </h3>
      <div style=3D"color:#006621;line-height:18px">A Smith, B Jones - arXi=
v preprint arXiv:2601.12345, 2026</div>
      <div class=3D"gse_alrt_sni" style=3D"line-height:17px">
        We introduce a lightweight distillation method enabling 3B paramete=
r language<br>
        models to perform structured scientific extraction on consumer CPUs=
.
      </div>
      <br>

      <h3 style=3D"font-weight:normal;margin:0;font-size:17px;line-height:2=
0px;">
        <a href=3D"https://example.org/papers/memory-aware-compression" cla=
ss=3D"gse_alrt_title" style=3D"font-size:17px;color:#1a0dab;line-height:22p=
x">
          Memory-Aware Context Compression for Academic PDFs
        </a>
      </h3>
      <div style=3D"color:#006621;line-height:18px">C Lee, D Patel - Journa=
l of Machine Learning Systems, 2026</div>
      <div class=3D"gse_alrt_sni" style=3D"line-height:17px">
        Extracting structured insights from long research papers under stri=
ct 4K token budgets remains challenging...
      </div>
      <br>

      <div style=3D"border-top:1px solid #e5e5e5;padding-top:16px">
        <a href=3D"https://scholar.google.com/scholar_alerts?view_op=3Dcanc=
el_alert_options">Cancel alert</a>
      </div>
    </div>
  </body>
</html>

--000000000000a1b2c30612345678--
"""


def test_parse_eml_extracts_titles_urls_and_snippets(tmp_path: Path) -> None:
    eml_file = tmp_path / "alert.eml"
    eml_file.write_text(MOCK_SCHOLAR_EML, encoding="utf-8")

    papers = parse_alert(eml_file)

    assert len(papers) == 2
    assert isinstance(papers[0], PaperItem)

    assert papers[0].title == "Efficient Local Reasoning with Small Language Models"
    assert papers[0].url == "https://arxiv.org/abs/2601.12345"
    assert "lightweight distillation method" in papers[0].snippet

    assert papers[1].title == "Memory-Aware Context Compression for Academic PDFs"
    assert papers[1].url == "https://example.org/papers/memory-aware-compression"
    assert "strict 4K token budgets" in papers[1].snippet


def test_parse_html_fallback_anchors_without_gse_class(tmp_path: Path) -> None:
    html_file = tmp_path / "forwarded_alert.html"
    html_file.write_text(
        """
        <html><body>
          <h3>
            <a href="https://scholar.google.com/scholar_url?url=https://arxiv.org/abs/2602.99999&hl=en">
              [PDF] Zero-Key Academic Retrieval at Scale
            </a>
          </h3>
          <div style="color:#006621">J Doe - 2026</div>
          <div>A zero-configuration pipeline for open-access literature discovery.</div>
          <a href="https://scholar.google.com/scholar_alerts?view_op=cancel">Cancel alert</a>
        </body></html>
        """,
        encoding="utf-8",
    )

    papers = parse_alert(html_file)

    assert len(papers) == 1
    assert papers[0].title == "Zero-Key Academic Retrieval at Scale"
    assert papers[0].url == "https://arxiv.org/abs/2602.99999"
    assert "zero-configuration pipeline" in papers[0].snippet


def test_parse_eml_plain_text_fallback(tmp_path: Path) -> None:
    plain_eml = tmp_path / "plain_only.eml"
    plain_eml.write_text(
        """\
From: scholaralerts-noreply@google.com
To: user@example.com
Subject: New results
MIME-Version: 1.0
Content-Type: text/plain; charset="UTF-8"

[PDF] Structured Summarization on Edge Hardware
M Wang, K Liu - Conference on Efficient AI, 2026
Benchmarking 3B models on scientific extraction benchmarks.
https://scholar.google.com/scholar_url?url=https://arxiv.org/abs/2603.54321&hl=en

Cancel alert: https://scholar.google.com/scholar_alerts?view_op=cancel
""",
        encoding="utf-8",
    )

    papers = parse_alert(plain_eml)

    assert len(papers) == 1
    assert papers[0].title == "Structured Summarization on Edge Hardware"
    assert papers[0].url == "https://arxiv.org/abs/2603.54321"
    assert "Benchmarking 3B models" in papers[0].snippet
