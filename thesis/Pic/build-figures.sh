#!/bin/sh
# Builds the figures drawn with TikZ/pgfplots: Pic/<folder>/src/<name>.tex -> Pic/<folder>/<name>.pdf.
# Run from the thesis folder (the figures use the thesis fonts in Style/Fonts):
#   sh Pic/build-figures.sh            all figures
#   sh Pic/build-figures.sh NAME ...   only these (e.g. architecture)
set -e
tmp=$(mktemp -d)
for src in Pic/*/src/*.tex; do
  name=$(basename "$src" .tex)
  [ "$name" = test ] && continue
  if [ $# -gt 0 ]; then case " $* " in *" $name "*) ;; *) continue ;; esac; fi
  dir=$(dirname "$(dirname "$src")")
  xelatex -interaction=nonstopmode -halt-on-error -output-directory="$tmp" "$src" > "$tmp/$name.out" 2>&1 \
    || { echo "FAILED: $src (see $tmp/$name.log)"; grep -A4 '^!' "$tmp/$name.log" | head -20; exit 1; }
  cp "$tmp/$name.pdf" "$dir/$name.pdf"
  echo "built $dir/$name.pdf"
done
