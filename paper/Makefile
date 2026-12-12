.PHONY: all clean

all: main.pdf

main.pdf: main.tex references.bib $(wildcard sections/*.tex) $(wildcard figures/*)
	@if command -v tectonic >/dev/null 2>&1; then \
		tectonic -X compile main.tex; \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode main.tex; \
	else \
		echo "Install tectonic (brew install tectonic) or TeX Live (latexmk) to build main.pdf"; \
		exit 1; \
	fi

clean:
	rm -f main.pdf main.aux main.bbl main.blg main.log main.out main.fls main.fdb_latexmk
