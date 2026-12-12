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

The template's IR fonts (IRNazanin, IRTitr, IranNastaliq) are used when they are installed. Otherwise
the free FarsiWeb fonts in `Style/Fonts` (Nazli, Titr; GPL, see `FarsiWeb-COPYRIGHT.txt`) are used, so
the thesis compiles anywhere. The bismillah page uses Amiri, which TeX Live includes.

## Contents

- `Chapters/`: the six chapters, the two abstracts and the English title page. The template's
  "Simulation" chapter is the results chapter (`Results.tex`, «نتایج»).
- `ETC/`: front pages, terms (`words.tex`, in Persian alphabetical order), abbreviations
  (`abbre.tex`) and the bibliography (`library.bib`, only works cited in the text).
- `Pic/`: figures. The names of the student, the supervisor and the examiners are left empty.

## Figure 1 of chapter 5 (qualitative comparison)

All panels of that figure except our row are reproduced from GARF's paper (Li et al., ICCV 2025), as
its caption says. They are not committed here (`Pic/Teaser/*_jigsaw.png`, `*_pfpp.png`, `*_garf.png`,
`*_gt.png`); `paper/figures/src/teaser/build.sh` extracts them from GARF's paper. Without them the
figure shows empty frames in their place.
