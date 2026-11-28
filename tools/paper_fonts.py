"""Matplotlib text in the fonts of the paper (acmart sigconf, built with Tectonic).

The paper sets its 9 pt text in Linux Libertine, code in Inconsolata, math in Libertinus Math
(whose italic letters are Libertine's), and \\mathcal in Latin Modern Math, whose calligraphic
capitals are those of Computer Modern (matplotlib's cmsy10). rc() returns rcParams that set
figure text in the same faces; the OpenType files come from SFC_PAPER_FONT_DIR, Tectonic's
cache, or kpsewhich. Without Linux Libertine, rc() falls back to STIX.
"""
from __future__ import annotations

import functools
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

BODY_PT = 9
FAMILY = "Linux Libertine O"
FONTS = {"regular": "LinLibertine_R", "italic": "LinLibertine_RI", "bold": "LinLibertine_RB",
         "mono": "Inconsolatazi4-Regular", "math": "LibertinusMath-Regular"}
# Data plots at print size: labels and titles in the body size, ticks and legends 1 pt smaller.
PLOT_SIZES = {"font.size": BODY_PT, "axes.titlesize": BODY_PT, "axes.labelsize": BODY_PT,
              "figure.labelsize": BODY_PT, "xtick.labelsize": BODY_PT - 1,
              "ytick.labelsize": BODY_PT - 1, "legend.fontsize": BODY_PT - 1}
NOTE_PT = BODY_PT - 2  # values written next to plotted points
# PostScript names of the faces that rc() embeds.
EMBEDDED = frozenset({"LinLibertineO", "LinLibertineOI", "LinLibertineOB",
                      "Inconsolatazi4-Regular", "LibertinusMath-Regular", "Cmsy10"})


def find_font(stem: str) -> Optional[Path]:
    """Locate an OpenType font of the paper's TeX distribution."""
    name = stem + ".otf"
    override = os.environ.get("SFC_PAPER_FONT_DIR")
    folders = [Path(override)] if override else []
    for cache in (Path.home() / "Library/Caches/Tectonic",
                  Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "Tectonic"):
        folders.extend(sorted(cache.glob("bundles/data/*")))
    for folder in folders:
        if (folder / name).is_file():
            return folder / name
    try:
        found = subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
    except OSError:
        found = ""
    return Path(found) if found else None


def truetype_copy(source: Path) -> Path:
    """Matplotlib embeds only TrueType outlines as Type 42, so convert CFF outlines once."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    target = Path(tempfile.gettempdir()) / "sfc_paper_fonts" / (source.stem + ".ttf")
    if target.is_file() and target.stat().st_mtime >= source.stat().st_mtime:
        return target
    font = TTFont(str(source), recalcTimestamp=False)
    order, glyphs = font.getGlyphOrder(), font.getGlyphSet()
    glyf = newTable("glyf")
    glyf.glyphOrder, glyf.glyphs = order, {}
    for name in order:
        pen = TTGlyphPen(glyphs)
        glyphs[name].draw(Cu2QuPen(pen, max_err=1.0, reverse_direction=True))
        glyf[name] = pen.glyph()
    font["glyf"], font["loca"] = glyf, newTable("loca")
    for tag in ("CFF ", "VORG"):
        if tag in font:
            del font[tag]
    maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for field in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs",
                  "maxInstructionDefs", "maxStackElements", "maxSizeOfInstructions",
                  "maxComponentElements"):
        setattr(maxp, field, 0)
    maxp.maxZones = 1
    font["maxp"] = maxp
    post = font["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, order
    font["head"].glyphDataFormat = 0
    font.sfntVersion = "\x00\x01\x00\x00"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name("%s.%d.tmp" % (target.name, os.getpid()))
    font.save(str(partial))
    partial.replace(target)
    return target


@functools.lru_cache(maxsize=None)
def _register() -> Tuple[str, ...]:
    """Add the paper's fonts to matplotlib once; return the roles (keys of FONTS) found."""
    from matplotlib import font_manager

    paths = {role: find_font(stem) for role, stem in FONTS.items()}
    if not all(paths[role] for role in ("regular", "italic", "bold")):
        print("warning: Linux Libertine not found (set SFC_PAPER_FONT_DIR); using STIX",
              file=sys.stderr)
        return ()
    for path in paths.values():
        if path is not None:
            font_manager.fontManager.addfont(str(truetype_copy(path)))
    return tuple(role for role, path in paths.items() if path is not None)


def rc(**sizes: float) -> Dict[str, object]:
    """rcParams for figure text in the paper's fonts, at the given sizes (e.g. font.size)."""
    found = _register()
    params: Dict[str, object] = {**sizes, "pdf.fonttype": 42, "ps.fonttype": 42}
    if not found:
        return {**params, "font.family": "STIXGeneral", "mathtext.fontset": "stix"}
    params.update({"font.family": FAMILY, "mathtext.fontset": "custom",
                   "mathtext.rm": "Libertinus Math" if "math" in found else FAMILY,
                   "mathtext.it": FAMILY + ":italic", "mathtext.bf": FAMILY + ":bold",
                   "mathtext.cal": "cmsy10", "mathtext.fallback": "stix"})
    if "mono" in found:
        params["font.monospace"] = ["Inconsolatazi4", "DejaVu Sans Mono"]
    return params
