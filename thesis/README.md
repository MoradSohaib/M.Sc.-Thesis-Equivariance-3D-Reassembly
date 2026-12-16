# Thesis (Persian)

The M.Sc. thesis on RIVET, written in Persian on the university's LaTeX template
(Iran University of Science and Technology).

## Compile

XeLaTeX is required (the template uses XePersian):

```bash
latexmk -xelatex -outdir=build Thesis.tex
```

or by hand: `xelatex Thesis`, `bibtex Thesis`, `xelatex Thesis`, `xelatex Thesis`.

On Ubuntu the needed TeX packages are in `texlive-xetex`, `texlive-lang-arabic` (xepersian, bidi,
persian-bib) and `texlive-science` (algorithms).

## Style

The template reads its style from `../../../Boostan/tex/Boostan-Thesis.tex`, which is not part of the
template. `Thesis.tex` uses that style when it is there and `Style/Boostan-Lite.tex` otherwise. The
stand-in defines what this thesis uses: the title and front pages, chapter and page style, the list of
figures with thumbnails (`\lofimage`), terms with an English footnote at their first use (`\newword`,
`\newacronym`, `\gls`), the list of abbreviations and the two dictionaries at the end.

## Fonts

The stand-in follows the template's sizes (Nazanin at 1.25 times the class size, 12.45pt body text, 22.7pt
between lines). Fonts, in order of preference: the template's IR fonts (IRNazanin, IRTitr, IRZar,
IranNastaliq, Besmellah2) when installed, then the B fonts (B Nazanin, B Titr, B Zar), and otherwise the free
FarsiWeb fonts in `Style/Fonts` (Nazli, Titr; GPL, see `FarsiWeb-COPYRIGHT.txt`), so the thesis compiles
anywhere. Digits in math are set in Nazli, which has the Persian decimal separator the B fonts lack.

## Contents

- `Chapters/`: the six chapters, the two abstracts and the English title page. The template's
  "Simulation" chapter is the results chapter (`Results.tex`, «نتایج»).
- `ETC/`: front pages, terms (`words.tex`, in Persian alphabetical order), abbreviations
  (`abbre.tex`) and the bibliography (`library.bib`, only works cited in the text).
- `Pic/`: figures. The names of the student, the supervisor and the examiners are left empty.

## Figures

As in the template's `Pic` folder, each drawn figure is a standalone document: `Pic/<folder>/src/<name>.tex`
(TikZ or pgfplots, sharing `Pic/figpreamble.tex`) is built into `Pic/<folder>/<name>.pdf`, which the chapters
include. Build them from this folder, so that they use the thesis fonts:

```bash
sh Pic/build-figures.sh            # all figures
sh Pic/build-figures.sh tokens     # one figure
```

The figures computed from numbers have their generators in `Pic/<folder>/gen` (Python 3, standard library):
the token quotas, the head weighting, the geometric stage, the equivariance errors and the vector-neuron
tables write their `src` files directly; the training curves, hit rates and edge sweep read the dossier's
`data` folder. The overview and augmentation figures are the paper's (`paper/figures/src`) rebuilt without
text (`Pic/Method/gen/vector_textless.py`, which needs numpy and fontTools, then `paper/figures/src/svg2pdf.js`
for `<name>_bg.pdf`); their Persian labels (`persian_labels.py`) are set by XeLaTeX at the same places
(`persian_overlay.py`).

## Figure 1 of chapter 5 (qualitative comparison)

All panels of that figure except our row are reproduced from GARF's paper (Li et al., ICCV 2025), as
its caption says. They are not committed here (`Pic/Teaser/*_jigsaw.png`, `*_pfpp.png`, `*_garf.png`,
`*_gt.png`); `paper/figures/src/teaser/build.sh` extracts them from GARF's paper. Without them the
figure shows empty frames in their place.
