#!/bin/sh
# Build the arXiv upload: arxiv-source/ (one main.tex, its .bbl, only the files it uses) -> arxiv-source.zip,
# plus arxiv-preview.pdf compiled from exactly that source.  Usage: cd paper && sh make_arxiv.sh
set -e
cd "$(dirname "$0")"
./build_all.sh >/dev/null                       # refresh tables/PDFs and paper_arxiv.bbl
rm -rf arxiv-source arxiv-source.zip && mkdir -p arxiv-source/tables
{ echo '\pdfoutput=1'; echo '\def\ARXIV{1}'; cat paper_acl.tex; } > arxiv-source/main.tex
cp abstract.tex acl.sty acl_natbib.bst natbib.sty appendix.tex body.tex notation.tex lr_acc_tables.tex \
   dps_llm_training_curve.png multi_model_benchmark_comparison.png pair_divergence.png arxiv-source/
cp tables/*.tex arxiv-source/tables/
cp paper_arxiv.bbl arxiv-source/main.bbl
(cd arxiv-source && for i in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null; done \
  && cp main.pdf ../arxiv-preview.pdf && rm -f main.aux main.log main.out main.pdf)
(cd arxiv-source && zip -qr ../arxiv-source.zip .)
echo "arxiv-source.zip ($(unzip -l arxiv-source.zip | tail -1 | awk '{print $2}') files), arxiv-preview.pdf"
