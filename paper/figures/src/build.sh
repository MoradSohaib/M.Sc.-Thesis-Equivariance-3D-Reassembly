#!/bin/bash
# Build the overview figure (Fig. 2) and the augmentation figure (Fig. 4): ../<name>.svg with real text, to
# edit, and ../<name>.pdf for LaTeX, made from a copy with the text turned into outlines, so the PDF embeds no fonts.
# Then the matplotlib figures: the scanned-break figure (Fig. 3, ../scans.pdf, from scans_data.npz; rebuild that with
# prepare_scans_data.py, see its docstring) and the fragment-count figure (../pieces.pdf, from the CSV notebook 7
# writes as pieces_everyday_val.csv; PIECES_CSV below). Figure 1 has its own pipeline: teaser/build.sh.
#
# needs: python3 with numpy and fontTools; node with playwright (Chromium); the Latin Modern fonts of TeX Live
#        (lmroman10-*.otf and latinmodern-math.otf; paths at the top of svgtext.py).
# To rebuild overview_data.npz from the dossier's scene dump: python3 prepare_overview_data.py (needs fast_simplification).
# To rebuild augment_data.npz from the project website's data and branch V8:
#   python3 prepare_augment_data.py <site>/data <V8 checkout>/src augment_data.npz (needs scipy).
# Without node, Inkscape gives the same PDF: inkscape ../overview.svg --export-text-to-path --export-filename=../overview.pdf
set -e
cd "$(dirname "$0")"
python3 make_overview.py ../overview.svg
node svg2pdf.js ../overview_paths.svg ../overview.pdf
rm -f ../overview_paths.svg
python3 make_augment.py ../augment.svg
node svg2pdf.js ../augment_paths.svg ../augment.pdf
rm -f ../augment_paths.svg
python3 make_scans.py
if [ -n "${PIECES_CSV:-}" ]; then python3 make_pieces.py "$PIECES_CSV"; fi
