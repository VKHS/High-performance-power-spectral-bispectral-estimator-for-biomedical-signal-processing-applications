"""The README's large single plots (python/scripts/make_readme_panels.py) and the repository's authorship."""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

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
    assert len(sheet_stems) == 28 + 14 and len(paper_stems) == 3 * 2 + 9 * 3  # 14 plots of the hardware sheets fig32 to fig37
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
    assert len(paths) == len(set(paths)) == 29 + 75  # 29 sheets, 75 large single plots
    for p in paths:
        assert (ROOT / p).is_file(), p
    for line in README.splitlines():
        assert len(re.findall(r"!\[[^\]]*\]\([^)]+\)|<img ", line)) <= 1, line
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
