# Convenience targets for the existing Python CLI.
.DEFAULT_GOAL := help
.PHONY: help setup health demo replay replay-demo live plan live-budget lint format test dirs

UV ?= uv
INPUT ?=
# Resolve the default Unicode filename in Python (also works on older Windows make).
APP = $(UV) run $(UV_RUN_OPTS) python -c "import runpy,sys; module,source,*args=sys.argv[1:]; sys.argv=[module,source or '\u0417\u0430\u044f\u0432\u043a\u0438.json',*args]; runpy.run_module(module,run_name='__main__')"
OUT ?= run-output
PROVIDER ?= groq
MAX_CALLS ?= 1
CONFIRM_FREE ?= 0
HEALTH_MODE ?= demo
BACKUP_GEMINI ?= 0
BUDGET_REQUESTS ?=
BUDGET_TOKENS ?=
RULES_FIRST ?= 0

help:
	@echo make setup        - install locked dependencies
	@echo make health       - check local input and configuration, no API
	@echo make demo         - synthetic responses, no API
	@echo make replay       - reproduce 300 rows from saved real responses
	@echo make replay-demo  - reproduce a demo using its journal
	@echo make live CONFIRM_FREE=1 - real API, confirm free quota first
	@echo make plan         - calculate free Groq budget without API
	@echo make live-budget  - real Groq calls after confirming remaining quota
	@echo make test         - run tests
	@echo make lint         - check code style and types
	@echo make format       - format code

setup:
	$(UV) sync --frozen

dirs:
	@$(UV) run python -c "from pathlib import Path; import sys; Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)" "$(OUT)"

health:
	$(APP) app.health "$(INPUT)" --mode "$(HEALTH_MODE)" $(if $(filter live,$(HEALTH_MODE)),--provider "$(PROVIDER)" $(if $(filter 1,$(BACKUP_GEMINI)),--backup-gemini),)

demo: dirs
	$(eval DEMO_RUN_ID := $(shell $(UV) run python -c "from uuid import uuid4; print(uuid4().hex[:12])"))
	$(if $(DEMO_RUN_ID),,$(error Could not generate unique demo run ID))
	@echo Events and errors: $(OUT)/demo-events-$(DEMO_RUN_ID).jsonl
	$(APP) app "$(INPUT)" --demo --rules-first --journal "$(OUT)/demo.jsonl" -o "$(OUT)/demo-report.json" --metrics "$(OUT)/demo-metrics-$(DEMO_RUN_ID).json" --log-json 2>"$(OUT)/demo-events-$(DEMO_RUN_ID).jsonl"
	@echo Demo report: $(OUT)/demo-report.json
	@echo Metrics: $(OUT)/demo-metrics-$(DEMO_RUN_ID).json

replay: dirs
	$(UV) run python -m tools.replay_final --out "$(OUT)/final"

replay-demo: dirs
	$(APP) app "$(INPUT)" --replay --rules-first --journal "$(OUT)/demo.jsonl" -o "$(OUT)/demo-replay.json"

live: dirs
	$(if $(filter 1,$(CONFIRM_FREE)),,$(error Confirm free quota explicitly: make live CONFIRM_FREE=1))
	$(APP) app "$(INPUT)" --live --provider "$(PROVIDER)" --confirm-free --max-calls "$(MAX_CALLS)" --journal "$(OUT)/live-$(PROVIDER).jsonl" -o "$(OUT)/live-$(PROVIDER)-report.json" --metrics "$(OUT)/live-$(PROVIDER)-metrics.json" --log-json $(if $(filter 1,$(BACKUP_GEMINI)),--backup-gemini "$(OUT)/live-gemini-backup.jsonl",) 2>"$(OUT)/live-$(PROVIDER)-events.jsonl"

plan live-budget: UV_RUN_OPTS = --extra planning

plan:
	$(APP) tools.budget_plan "$(INPUT)" --requests-left "$(if $(BUDGET_REQUESTS),$(BUDGET_REQUESTS),100)" --tokens-left "$(if $(BUDGET_TOKENS),$(BUDGET_TOKENS),200000)" $(if $(filter 1,$(RULES_FIRST)),--rules-first,)

live-budget: dirs
	$(if $(filter 1,$(CONFIRM_FREE)),,$(error Confirm free quota explicitly))
	$(if $(BUDGET_REQUESTS),,$(error Specify remaining BUDGET_REQUESTS))
	$(if $(BUDGET_TOKENS),,$(error Specify remaining BUDGET_TOKENS))
	$(APP) app "$(INPUT)" --live --provider groq --confirm-free --budget-requests "$(BUDGET_REQUESTS)" --budget-tokens "$(BUDGET_TOKENS)" $(if $(filter 1,$(RULES_FIRST)),--rules-first,) --journal "$(OUT)/live-groq.jsonl" -o "$(OUT)/live-groq-report.json" --metrics "$(OUT)/live-groq-metrics.json" --log-json 2>"$(OUT)/live-groq-events.jsonl"

lint:
	$(UV) run ruff check app tests
	$(UV) run ruff format --check app tests
	$(UV) run mypy

format:
	$(UV) run ruff format app tests

test:
	$(UV) run pytest
