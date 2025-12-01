#==================================================================================================
# HELP
#==================================================================================================
help:
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[32m%-20s\033[0m %s\n", $$1, $$2}'

#==================================================================================================
# STANDARD TARGETS
#==================================================================================================
.PHONY: check-lint fix-lint check-format fix-format

check-lint:  ## Run project lint check
	@uv run ruff check .

fix-lint:  ## Run project lint fix
	@uv run ruff check --fix .

check-format:  ## Run project format check
	@uv run ruff format . --check

fix-format:  ## Run formatting for the project
	@uv run ruff format .

run-flowsheet: ## Run the heat pump flowsheet 
	@uv run python -m flowsheet.flowsheet
