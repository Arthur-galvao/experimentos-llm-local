# Makefile for the Dory compression paper scaffold (docs/paper/latex/).
# Requires: pdflatex + bibtex (TeX Live / MiKTeX), and SVG sources converted
# to PDF under ../figures/ (Inkscape or rsvg-convert) before final render;
# figures are optional (placeholders render if the PDFs are absent).

PDF      = main
LATEX    = pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX   = bibtex

.PHONY: pdf bib clean cleanall

pdf: $(PDF).tex references.bib
	$(LATEX) $(PDF).tex
	$(BIBTEX) $(PDF)
	$(LATEX) $(PDF).tex
	$(LATEX) $(PDF).tex

bib: $(PDF).tex references.bib
	$(LATEX) $(PDF).tex
	$(BIBTEX) $(PDF)
	$(LATEX) $(PDF).tex
	$(LATEX) $(PDF).tex

clean:
	@rm -f *.aux *.log *.out *.toc *.blg *.bbl

cleanall: clean
	@rm -f $(PDF).pdf
