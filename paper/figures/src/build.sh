#!/bin/bash
# Build the overview figure (Fig. 2): ../overview.svg with real text, to edit, and ../overview.pdf for LaTeX,
# made from a copy with the text turned into outlines, so the PDF embeds no fonts.
#
# needs: python3 with numpy and fontTools; node with playwright (Chromium); the Latin Modern fonts of TeX Live
#        (lmroman10-*.otf and latinmodern-math.otf; paths at the top of svgtext.py).
# To rebuild overview_data.npz from the dossier's scene dump: python3 prepare_overview_data.py (needs fast_simplification).
# Without node, Inkscape gives the same PDF: inkscape ../overview.svg --export-text-to-path --export-filename=../overview.pdf
set -e
cd "$(dirname "$0")"
python3 make_overview.py ../overview.svg
node svg2pdf.js ../overview_paths.svg ../overview.pdf
rm -f ../overview_paths.svg
