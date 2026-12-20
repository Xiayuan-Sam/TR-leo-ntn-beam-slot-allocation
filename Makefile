PYTHON ?= $(shell if test -x .venv/bin/python; then echo .venv/bin/python; else echo python3; fi)
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
TECTONIC ?= tectonic

.PHONY: test sensitivity p1 full-pass-quota full-pass-baselines full-pass-final pricing report html all

test:
	$(PYTHON) -m unittest test_beam_slot_allocation -v

sensitivity:
	$(PYTHON) run_sensitivity_experiments.py --output-dir results --budget-ms 1000 --lns-ms 250 --exact-time-s 5
	$(PYTHON) plot_sensitivity_results_en.py

p1:
	$(PYTHON) run_p1_experiments.py --output-dir results

full-pass-quota:
	$(PYTHON) run_large_pass_experiment.py \
		--methods cold_service --no-candidate-optimal --skip-plot --stem full_pass_313_quota

full-pass-baselines:
	$(PYTHON) run_large_pass_experiment.py \
		--methods interleaved_service,multistart_service \
		--no-candidate-optimal --skip-plot --stem full_pass_313_strong_baselines

full-pass-final:
	$(PYTHON) run_large_pass_experiment.py --budget-ms 1000

pricing:
	$(PYTHON) run_large_pass_pricing.py

report:
ifneq ($(wildcard technical_report/main.tex),)
	$(PYTHON) technical_report/plot_flow.py
	$(PYTHON) technical_report/generate_results.py
	$(PYTHON) plot_sensitivity_results_en.py
	@if command -v "$(TECTONIC)" >/dev/null; then \
		cd technical_report && "$(TECTONIC)" main.tex; \
	else \
		$(PYTHON) technical_report/portable_pdf.py; \
	fi
else
	@printf '%s\n' 'LaTeX sources are required to build the report. The compiled PDF is in technical_report/main.pdf.' >&2
	@exit 1
endif

html:
	$(PYTHON) technical_report/build_html.py

all: test sensitivity p1 full-pass-quota full-pass-baselines full-pass-final pricing
ifneq ($(wildcard technical_report/main.tex),)
	$(MAKE) report
endif
