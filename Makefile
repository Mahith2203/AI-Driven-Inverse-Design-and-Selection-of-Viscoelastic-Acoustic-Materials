.PHONY: install test quick all study thesis clean

install:
	pip install -r requirements.txt

test:
	python -m pytest -q

quick:            ## ~1 min smoke run of the full pipeline
	./run_all.sh configs/quick.yaml

all:              ## full run (~20 min on a laptop CPU)
	./run_all.sh configs/default.yaml

study:            ## fine-tuning / ablation study (~40 min) + figures
	python scripts/08_finetuning_study.py && python scripts/09_plot_study.py

thesis:           ## export results to LaTeX, copy figures, build thesis/main.pdf
	python scripts/10_concept_figures.py
	python scripts/12_output_figures.py
	python scripts/13_replot_figures.py
	python scripts/14_validation.py
	python scripts/11_export_thesis_numbers.py
	for f in $$(grep -ho 'includegraphics\[[^]]*\]{[^}]*}' thesis/chapters/*.tex | sed 's/.*{\(.*\)}/\1/'); do \
	  [ -f results/figures/$$f ] && cp results/figures/$$f thesis/figures/ || true; done
	cd thesis && latexmk -pdf -interaction=nonstopmode main.tex

clean:
	rm -rf data/processed/*.npz data/processed_quick results_quick results/models
