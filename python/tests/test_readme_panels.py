"""The README's large single plots (python/scripts/make_readme_panels.py), the repository's authorship, licence and citation."""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "scripts"))

import make_readme_panels as mp  # noqa: E402
from btpsd import viz  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")
MANIFEST = json.loads((ROOT / "docs" / "figures" / "panels" / "manifest.json").read_text())


def _stem(entry: dict) -> str:
    return entry["file"].rsplit("/", 1)[1].rsplit(".", 1)[0]


def test_manifest_lists_exactly_the_panels_the_script_makes():
    sheet_stems = [name for _, panels in mp.SHEETS.values() for _, name, _, _ in panels]
    paper_stems = [stem for plots in mp.paper_specs().values() for stem, _ in plots]
    assert sorted(_stem(m) for m in MANIFEST) == sorted(sheet_stems + paper_stems)
    # 14 plots of the hardware sheets fig32 to fig37, 14 of the higher-order-spectra sheets fig38 to fig45
    assert len(sheet_stems) == 28 + 14 + 14 and len(paper_stems) == 3 * 2 + 9 * 3
    on_disk = sorted(p.relative_to(ROOT).as_posix() for d in (mp.PANELS, mp.PAPER_PANELS) for p in d.iterdir() if p.name != "manifest.json")
    assert on_disk == sorted(m["file"] for m in MANIFEST)


@pytest.mark.parametrize("entry", MANIFEST, ids=_stem)
def test_every_panel_exists_and_has_its_display_size(entry):
    path = ROOT / entry["file"]
    assert (ROOT / entry["source"]).is_file()
    with Image.open(path) as im:
        w, h = im.size
    if entry["file"].startswith("docs/figures/panels/"):
        # drawn at 200 dpi for 100 page pixels per inch: shown at half its pixel size, sharp on high-density screens
        assert entry["width"] == round(w * 100 / mp.DPI) and entry["height"] == round(h * 100 / mp.DPI)
        assert 540 <= entry["width"] <= 880
    else:
        assert entry["width"] == (min(w, 880) if w > 1.25 * h else 640)


@pytest.mark.parametrize("entry", MANIFEST, ids=_stem)
def test_readme_shows_every_panel_with_its_caption_one_per_row(entry):
    alt = html.escape(entry["caption"].replace("`", ""), quote=True)
    tag = f'<img src="{entry["file"]}" width="{entry["width"]}" alt="{alt}">\\\n{entry["caption"]}\n'
    assert README.count(tag) == 1


def test_every_image_in_the_readme_exists_and_none_shares_a_row():
    paths = [p for p in re.findall(r"!\[[^\]]*\]\(([^)]+\.(?:png|jpg|svg))\)", README) if not p.startswith("http")]
    paths += re.findall(r'<img src="([^"]+)"', README)
    assert len(paths) == len(set(paths)) == 37 + 89  # 37 sheets, 89 large single plots
    for p in paths:
        assert (ROOT / p).is_file(), p
    for line in README.splitlines():  # the badges (remote images) share the first row; figures never share one
        figures = [m for m in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", line) if not m.startswith("http")]
        assert len(figures) + line.count("<img ") <= 1, line
    assert not re.search(r"(?m)^\|.*(!\[|<img)", README), "no image in a table row"


def test_paper_bispectra_are_cut_into_three_plots_at_their_widest_gaps():
    for n in range(24, 33):
        src = next(mp.PAPER.glob(f"paperfig{n}_*.jpg"))
        gray = np.asarray(Image.open(src).convert("L")).astype(int)
        cuts = mp.cut_points(gray, 3)
        assert len(cuts) == 2
        widths = np.diff([0, *cuts, gray.shape[1]])
        assert all(0.25 * gray.shape[1] < w < 0.42 * gray.shape[1] for w in widths), (n, widths)
        assert all((gray[:, c] > 225).mean() > 0.995 for c in cuts), "every cut runs through white"


def test_paper_signal_figures_are_cut_along_the_signal_plot_frame():
    for n in (18, 19, 20):
        src = next(mp.PAPER.glob(f"paperfig{n}_*.jpg"))
        im = Image.open(src).convert("RGB")
        gray = np.asarray(im.convert("L")).astype(int)
        left, right = mp.cut_signal_psd(im, gray)
        width = gray.shape[1]
        assert 0.45 * width < left.size[0] < 0.55 * width and 0.45 * width < right.size[0] < 0.56 * width
        # the PSD keeps its axis label: its first ink columns hold the long vertical text, not just tick labels
        r = np.asarray(right.convert("L")).astype(int) < 170
        first = next(x for x in range(r.shape[1]) if r[:, x].any())
        ink_rows = r[:, first:first + 30].any(axis=1)
        assert ink_rows.sum() > 0.25 * r.shape[0], n
        # the signal plot does not: right of its frame only its last tick label is left, below the plot
        lf = np.asarray(left.convert("L")).astype(int) < 170
        xf = max(range(int(0.8 * lf.shape[1]), lf.shape[1]), key=lambda x: lf[:, x].mean())
        stray = lf[:, xf + 3:]
        rows = np.where(stray.any(axis=1))[0]
        assert rows.size == 0 or rows.min() > 0.75 * lf.shape[0], n


def test_hardware_plots_redrawn_at_readme_size_keep_their_type_scale():
    # the treemaps, timelines, ladder and activity plots are drawn again at README size by their own function
    redrawn = {"fig32_a_psd_logic_map", "fig34_b_critical_path", "fig35_a_psd_timeline", "fig36_a_psd_activity"}
    by_name = {_stem(m): m for m in MANIFEST}
    assert redrawn <= set(by_name)
    assert abs(mp.REDRAW_K - mp.TICK_PT / 6.2) < 1e-12
    for name in redrawn:
        assert by_name[name]["source"].startswith("docs/figures/fig3")


def test_the_save_hook_takes_the_sheet_and_writes_nothing(tmp_path):
    assert viz.SAVE_HOOK is None
    seen = []
    d = viz.Diagram(20, 10, "t")
    viz.SAVE_HOOK = lambda dia, stem: seen.append((dia, stem))
    try:
        d.save(tmp_path / "x")
    finally:
        viz.SAVE_HOOK = None
    assert seen == [(d, tmp_path / "x")] and not list(tmp_path.iterdir())
    d2 = viz.Diagram(20, 10, "t")
    d2.save(tmp_path / "y")
    assert (tmp_path / "y.png").is_file() and (tmp_path / "y.svg").is_file()


def test_the_repository_names_one_author():
    cff = (ROOT / "CITATION.cff").read_text()
    top, refs = cff.split("\nreferences:\n")
    authors = re.search(r"(?ms)^authors:\n(.*?)^\S", top).group(1)
    assert re.findall(r'family-names: "([^"]+)"', authors) == ["Khalili Sadaghiani"]
    assert "preferred-citation" not in cff, "GitHub would show the article, with its co-author, as the repository's citation"
    assert refs.startswith("  - type: article\n") and 'doi: "10.1016/j.vlsi.2024.102241"' in refs
    assert "Author of this repository: Abdolvahab Khalili Sadaghiani" in README
    # the citation points at the same repository as the CI badge of the README
    badge = re.search(r"\(https://github.com/([^/]+/[^/]+)/actions/workflows/ci.yml/badge.svg\)", README).group(1)
    assert re.search(rf'(?m)^repository-code: "https://github.com/{re.escape(badge)}"$', top)


DOI = "10.1016/j.vlsi.2024.102241"
DOI_URL = f"https://doi.org/{DOI}"


def _bibtex(kind: str) -> dict[str, str]:
    block = re.search(rf"```bibtex\n@{kind}\{{\w+,\n(.*?)\n\}}\n```", README, re.S)
    assert block, f"no @{kind} entry in the README"
    return dict(re.findall(r"(?m)^  (\w+)\s*= \{(.*)\},?$", block.group(1)))


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_the_repository_carries_the_mit_licence():
    paragraphs = [p for p in (ROOT / "LICENSE").read_text().split("\n\n") if p.strip()]
    assert len(paragraphs) == 5, "the MIT text alone, so that GitHub recognises the licence"
    assert paragraphs[0] == "MIT License"
    assert paragraphs[1] == "Copyright (c) 2025-2026 Abdolvahab Khalili Sadaghiani"
    assert paragraphs[2].startswith("Permission is hereby granted, free of charge, to any person obtaining a copy\n")
    assert paragraphs[3].startswith("The above copyright notice and this permission notice shall be included in all\n")
    assert paragraphs[4].startswith('THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\n')
    top = (ROOT / "CITATION.cff").read_text().split("\nreferences:\n")[0]
    assert re.search(r"(?m)^license: MIT$", top)
    assert _bibtex("software")["license"] == "MIT"
    assert "[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)" in README.split("\n## ")[0]
    licence = _flat(README.split("\n## License\n", 1)[1])
    assert "released under the [MIT License](LICENSE), copyright 2025-2026 Abdolvahab Khalili Sadaghiani" in licence
    # the article's figures stay outside the licence, in the README and next to the figures
    assert "The figures of the article in `docs/paper_figures/`" in licence and "copyright 2024 Elsevier B.V." in licence
    rights = _flat((ROOT / "docs" / "paper_figures" / "README.md").read_text())
    assert "are not covered by the repository's MIT License (`LICENSE`)" in rights
    if tomllib:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        assert project["license"] == "MIT" and project["license-files"] == ["LICENSE"]


def test_the_readme_cites_the_article_with_its_doi():
    cff = (ROOT / "CITATION.cff").read_text()
    top, refs = cff.split("\nreferences:\n")
    article = _bibtex("article")
    assert article["author"] == "Khalili Sadaghiani, AbdolVahab and Forouzandeh, Behjat"
    assert article["title"].replace("{", "").replace("}", "") == re.search(r'(?m)^    title: "([^"]+)"$', refs).group(1)
    assert article["journal"] == re.search(r'(?m)^    journal: "([^"]+)"$', refs).group(1) == "Integration, the VLSI Journal"
    assert (article["volume"], article["pages"], article["year"], article["doi"]) == ("99", "102241", "2024", DOI)
    for line in ('volume: "99"', 'start: "102241"', "year: 2024", f'doi: "{DOI}"', f'url: "{DOI_URL}"'):
        assert f"\n    {line}\n" in refs + "\n", line
    software = _bibtex("software")
    assert software["author"] == "Khalili Sadaghiani, Abdolvahab"
    assert software["title"].replace("{", "").replace("}", "") == re.search(r'(?m)^title: "([^"]+)"$', top).group(1)
    assert software["url"] == re.search(r'(?m)^repository-code: "([^"]+)"$', top).group(1)
    # the DOI is linked at the top of the README, in its citation section and wherever the docs name the article
    link = f"[doi:{DOI}]({DOI_URL})"
    head = README.split("\n## ")[0]
    assert link in head and f"[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.vlsi.2024.102241-blue)]({DOI_URL})" in head
    assert link in README.split("\n## Citation\n", 1)[1].split("\n## ")[0]
    for doc in ("docs/PAPER_TO_CODE.md", "docs/PAPER_NOTES.md", "docs/paper_figures/README.md"):
        assert link in (ROOT / doc).read_text(), doc
    if tomllib:
        assert tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["urls"]["Article"] == DOI_URL
