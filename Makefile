# =============================================================================
#  raidpy — Project Makefile
#
#  Everyday targets:
#    make clean                    Remove all build/cache/test artefacts
#    make format                   Run isort + black in-place
#    make install                  pip install -e .[dev,docs]
#    make test                     Run pytest  /  PYTEST_ARGS="-k name"
#    make coverage                 Run tests with HTML coverage report
#    make lint                     flake8 + mypy static analysis
#    make figures                  Generate all example PNG figures
#    make docs                     Build Sphinx HTML documentation
#    make build-dist               Format → clean → build sdist + wheel
#    make sync [MSG="..."]         Commit + push (replaces sync.sh)
#
#  Release targets:
#    make check   VERSION=X.Y.Z    Consistency check only (no changes)
#    make release VERSION=X.Y.Z    Full interactive release pipeline
#
#  Each release step describes what it will do and asks Y/N before running.
# =============================================================================

SHELL        := /bin/bash
.DEFAULT_GOAL := help
.ONESHELL:
.PHONY: help clean format install test coverage lint figures docs \
        build-dist publish sync check release

PYTHON  = python3
PIP     = pip3

VERSION      ?= __UNSET__
FULL_VER     := $(VERSION)
TAG          := v$(FULL_VER)
MSG          ?=

# --------------------------------------------------------------------------- #
help:
	@echo ""
	@echo "  raidpy — available targets"
	@echo "  ═══════════════════════════════════════════════════════════════"
	@echo "  Everyday"
	@echo "  ───────────────────────────────────────────────────────────────"
	@echo "  make clean                  Remove build/cache/test artefacts"
	@echo "  make format                 isort + black (in-place)"
	@echo "  make install                pip install -e .[dev,docs]"
	@echo "  make test                   Run pytest  /  PYTEST_ARGS=\"-k name\""
	@echo "  make coverage               Run tests with HTML coverage report"
	@echo "  make lint                   flake8 + mypy static analysis"
	@echo "  make figures                Generate all example PNG figures"
	@echo "  make docs                   Build Sphinx HTML documentation"
	@echo "  make build-dist             Format → clean → sdist + wheel"
	@echo "  make sync                   Commit all changes and push to GitHub"
	@echo "  make sync MSG=\"my message\"  Commit with a custom message"
	@echo ""
	@echo "  Release"
	@echo "  ───────────────────────────────────────────────────────────────"
	@echo "  make check   VERSION=X.Y.Z   Version consistency check (read-only)"
	@echo "  make release VERSION=X.Y.Z   Full release pipeline (interactive)"
	@echo "  ═══════════════════════════════════════════════════════════════"
	@echo ""

# --------------------------------------------------------------------------- #
#  clean — remove all build, cache, and test artefacts
# --------------------------------------------------------------------------- #
clean:
	@set -euo pipefail
	echo ""
	echo "  Cleaning build artefacts, caches, and test outputs..."
	echo ""
	rm -rf dist/ build/ docs/_build/
	rm -rf raidpy.egg-info/ *.egg-info/
	rm -rf .pytest_cache/ htmlcov/ .coverage coverage.xml
	find . -type d -name '__pycache__'        -not -path './.git/*' -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '.ipynb_checkpoints' -not -path './.git/*' -exec rm -rf {} + 2>/dev/null || true
	find . -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete 2>/dev/null || true
	echo "  ✔  Clean complete."
	echo ""

# --------------------------------------------------------------------------- #
#  format — isort → black
# --------------------------------------------------------------------------- #
format:
	@set -euo pipefail
	echo ""
	echo "  Running formatters (isort → black)..."
	echo ""
	isort .
	black .
	echo "  ✔  Format complete."
	echo ""

# --------------------------------------------------------------------------- #
#  install — editable install with dev + docs optional dependencies
# --------------------------------------------------------------------------- #
install:
	@set -euo pipefail
	echo ""
	echo "  Installing raidpy in editable mode with dev+docs dependencies..."
	$(PIP) install -e ".[dev,docs]"
	echo "  ✔  Done."
	echo ""

# --------------------------------------------------------------------------- #
#  test — run the pytest suite
# --------------------------------------------------------------------------- #
test: install
	@set -euo pipefail
	echo ""
	echo "  Running pytest..."
	echo ""
	pytest $(PYTEST_ARGS) --tb=short
	echo ""

# --------------------------------------------------------------------------- #
#  coverage — run tests and generate HTML coverage report
# --------------------------------------------------------------------------- #
coverage: install
	@set -euo pipefail
	echo ""
	echo "  Running pytest with coverage..."
	echo ""
	pytest \
	  --cov=raidpy \
	  --cov-report=term-missing \
	  --cov-report=html:htmlcov \
	  --tb=short
	echo ""
	echo "  ✔  HTML report: htmlcov/index.html"
	echo ""

# --------------------------------------------------------------------------- #
#  lint — flake8 style + mypy type checking
# --------------------------------------------------------------------------- #
lint:
	@set -euo pipefail
	echo ""
	echo "  Running flake8..."
	flake8 raidpy tests
	echo "  Running mypy..."
	mypy raidpy
	echo "  ✔  Lint complete."
	echo ""

# --------------------------------------------------------------------------- #
#  figures — run all example scripts to generate PNG figures
# --------------------------------------------------------------------------- #
figures: install
	@set -euo pipefail
	echo ""
	echo "  Generating example figures..."
	echo ""
	$(PYTHON) examples/plot_ne_profiles.py
	$(PYTHON) examples/plot_collision_profiles.py
	$(PYTHON) examples/plot_chemistry_comparison.py
	$(PYTHON) examples/plot_nox_accumulation.py
	echo "  ✔  Figures complete."
	echo ""

# --------------------------------------------------------------------------- #
#  docs — build Sphinx HTML documentation
# --------------------------------------------------------------------------- #
docs: install
	@set -euo pipefail
	echo ""
	echo "  Building Sphinx documentation..."
	$(MAKE) -C docs html
	echo "  ✔  docs/_build/html/index.html"
	echo ""

# --------------------------------------------------------------------------- #
#  build-dist — format + clean + build sdist + wheel
# --------------------------------------------------------------------------- #
build-dist:
	@set -euo pipefail
	echo ""
	echo "  Building source distribution and wheel..."
	echo "  (runs format → clean artefacts → python -m build)"
	echo ""
	isort .
	black .
	rm -rf dist/ build/ raidpy.egg-info/ *.egg-info/
	if ! $(PYTHON) -m build --version &>/dev/null; then
	  echo "  ⚠  python -m build not found — installing..."
	  $(PIP) install build
	fi
	$(PYTHON) -m build --sdist --wheel
	echo ""
	echo "  ✔  Build complete. Artifacts:"
	ls -lh dist/ | sed 's/^/    /'
	echo ""

# --------------------------------------------------------------------------- #
#  sync — stage all, commit (auto or custom message), push
#   Usage:  make sync
#           make sync MSG="feat: add polar chemistry"
# --------------------------------------------------------------------------- #
sync:
	@set -euo pipefail

	confirm() {
	  local prompt="$$1"
	  local reply
	  printf "\n  $$prompt  [y/N] → "
	  read -r reply
	  [[ "$${reply,,}" == "y" ]]
	}

	if git diff --quiet && git diff --cached --quiet && \
	   [ -z "$$(git ls-files --others --exclude-standard)" ]; then
	  echo ""
	  echo "  ✔  Nothing to sync — working tree is clean."
	  echo ""
	  exit 0
	fi

	if [[ -n "$(MSG)" ]]; then
	  COMMIT_MSG="$(MSG)"
	else
	  CHANGED=$$(git diff --name-only; git diff --cached --name-only; git ls-files --others --exclude-standard | head -6 | tr '\n' ',' | sed 's/,$$//')
	  COUNT=$$(  git diff --name-only; git diff --cached --name-only; git ls-files --others --exclude-standard | wc -l | tr -d ' ')
	  COMMIT_MSG="Update codebase: $${COUNT} file(s) changed — $${CHANGED}"
	fi

	CURRENT_BRANCH=$$(git rev-parse --abbrev-ref HEAD)

	echo ""
	echo "  Modified / untracked files:"
	git status --short | sed 's/^/    /'
	echo ""
	echo "  Will run:"
	echo "    git add -A"
	echo "    git commit -m \"$${COMMIT_MSG}\""
	echo "    git push origin $${CURRENT_BRANCH}"
	echo ""

	if confirm "Commit and push to origin/$${CURRENT_BRANCH}?"; then
	  git add -A
	  git commit -m "$${COMMIT_MSG}"
	  git push origin "$${CURRENT_BRANCH}"
	  echo ""
	  echo "  ✔  Done!  $$(git log --oneline -1)"
	  echo "     https://github.com/shibaji7/raidpy"
	else
	  echo "  ↳ Aborted."
	fi
	echo ""

# --------------------------------------------------------------------------- #
#  check — read-only version consistency check
# --------------------------------------------------------------------------- #
check:
	@set -euo pipefail
	if [[ "$(VERSION)" == "__UNSET__" ]]; then
	  echo ""
	  echo "  ERROR: No version provided.  Usage:  make check VERSION=2.0.0"
	  echo ""
	  exit 1
	fi
	if ! echo "$(VERSION)" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+$$'; then
	  echo "  ERROR: VERSION must be MAJOR.MINOR.PATCH (e.g. 2.0.0), got '$(VERSION)'"
	  exit 1
	fi
	echo ""
	echo "  Checking version consistency for $(FULL_VER) ..."
	echo ""
	INIT_VER=$$(grep -oP '(?<=__version__ = ")[^"]+' raidpy/__init__.py 2>/dev/null || echo "__missing__")
	TOML_VER=$$(grep -oP '(?<=^version = ")[^"]+' pyproject.toml 2>/dev/null || echo "(dynamic)")
	echo "  raidpy/__init__.py    __version__ = \"$${INIT_VER}\""
	echo "  pyproject.toml        version     = \"$${TOML_VER}\""
	echo ""
	if [[ "$${INIT_VER}" == "$(FULL_VER)" && ( "$${TOML_VER}" == "$(FULL_VER)" || "$${TOML_VER}" == "(dynamic)" ) ]]; then
	  echo "  ✔  All version references are consistent with $(FULL_VER)."
	else
	  echo "  ⚠  Inconsistency detected — run  make release VERSION=$(VERSION)  to fix."
	fi
	echo ""

# --------------------------------------------------------------------------- #
#  release — full interactive release pipeline
# --------------------------------------------------------------------------- #
release:
	@set -euo pipefail

	# ── 0. Validate input ─────────────────────────────────────────────────
	if [[ "$(VERSION)" == "__UNSET__" ]]; then
	  echo ""
	  echo "  ERROR: No version provided."
	  echo "  Usage:  make release VERSION=X.Y.Z   (e.g.  make release VERSION=2.1.0)"
	  echo ""
	  exit 1
	fi
	if ! echo "$(VERSION)" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+$$'; then
	  echo "  ERROR: VERSION must be MAJOR.MINOR.PATCH (e.g. 2.1.0), got '$(VERSION)'"
	  exit 1
	fi

	echo ""
	echo "╔══════════════════════════════════════════════════════════════╗"
	echo "║           raidpy  —  Release $(FULL_VER)                   "
	echo "║  Git tag  : $(TAG)                                          "
	echo "║  Remote   : git@github.com:shibaji7/raidpy.git              "
	echo "╚══════════════════════════════════════════════════════════════╝"
	echo ""

	confirm() {
	  local prompt="$$1"
	  local reply
	  printf "\n  $$prompt  [y/N] → "
	  read -r reply
	  [[ "$${reply,,}" == "y" ]]
	}
	skip_step() { echo "  ↳ Skipped."; }

	# ── 1. Version consistency check & update ─────────────────────────────
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo "  STEP 1 — Check & update version references"
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo ""

	INIT_VER=$$(grep -oP '(?<=__version__ = ")[^"]+' raidpy/__init__.py 2>/dev/null || echo "__missing__")
	TOML_VER=$$(grep -oP '(?<=^version = ")[^"]+' pyproject.toml 2>/dev/null || echo "(dynamic)")

	echo "  Current version references:"
	echo "    raidpy/__init__.py    __version__ = \"$${INIT_VER}\""
	echo "    pyproject.toml        version     = \"$${TOML_VER}\""
	echo ""
	echo "  Target version : $(FULL_VER)"
	echo ""

	NEED_INIT=false
	NEED_TOML=false
	[[ "$${INIT_VER}" != "$(FULL_VER)" ]] && { echo "  ⚠  __init__.py   → will be updated to \"$(FULL_VER)\""; NEED_INIT=true; }
	[[ "$${TOML_VER}" != "$(FULL_VER)" && "$${TOML_VER}" != "(dynamic)" ]] && { echo "  ⚠  pyproject.toml → will be updated to \"$(FULL_VER)\""; NEED_TOML=true; }

	if [[ "$$NEED_INIT" == "false" && "$$NEED_TOML" == "false" ]]; then
	  echo "  ✔  All version references already match $(FULL_VER)."
	else
	  if confirm "Apply version updates?"; then
	    if [[ "$$NEED_INIT" == "true" ]]; then
	      sed -i "s/__version__ = \"[^\"]*\"/__version__ = \"$(FULL_VER)\"/" raidpy/__init__.py
	      echo "  ✔  raidpy/__init__.py updated."
	    fi
	    if [[ "$$NEED_TOML" == "true" ]]; then
	      sed -i "s/^version = \"[^\"]*\"/version = \"$(FULL_VER)\"/" pyproject.toml
	      echo "  ✔  pyproject.toml updated."
	    fi
	  else
	    skip_step
	  fi
	fi

	# ── 2. Commit working tree ─────────────────────────────────────────────
	echo ""
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo "  STEP 2 — Commit working tree changes"
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo ""

	GIT_STATUS=$$(git status --short)
	if [[ -z "$$GIT_STATUS" ]]; then
	  echo "  ✔  Working tree is clean — nothing to commit."
	else
	  echo "  Modified / untracked files:"
	  git status --short | sed 's/^/    /'
	  echo ""
	  echo "  Will run:"
	  echo "    git add -A"
	  echo "    git commit -m \"chore: bump version to $(FULL_VER)\""
	  echo ""
	  if confirm "Commit all working-tree changes?"; then
	    git add -A
	    git commit -m "chore: bump version to $(FULL_VER)"
	    echo "  ✔  Committed."
	  else
	    skip_step
	  fi
	fi

	# ── 3. Create annotated git tag ────────────────────────────────────────
	echo ""
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo "  STEP 3 — Create annotated git tag"
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo ""

	TAG_SKIPPED=false
	if git tag | grep -q "^$(TAG)$$"; then
	  echo "  ⚠  Tag $(TAG) already exists locally."
	  if confirm "Delete and re-create tag $(TAG)?"; then
	    git tag -d $(TAG)
	    echo "  ✔  Old local tag deleted."
	  else
	    echo "  ↳ Keeping existing tag."
	    TAG_SKIPPED=true
	  fi
	fi

	if [[ "$$TAG_SKIPPED" != "true" ]]; then
	  DEFAULT_MSG="Release $(FULL_VER)"$$'\n\n'"Physics-based HF absorption framework — raidpy $(FULL_VER)"$$'\n\nChanges in this release:'$$'\n  - Bump version to $(FULL_VER)'
	  echo "  Will run:  git tag -a $(TAG) -m \"Release $(FULL_VER)\""
	  echo ""
	  if confirm "Create annotated tag $(TAG)?"; then
	    git tag -a $(TAG) -m "$$DEFAULT_MSG"
	    echo "  ✔  Tag $(TAG) created."
	  else
	    skip_step
	  fi
	fi

	# ── 4. Push commits to GitHub ──────────────────────────────────────────
	echo ""
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo "  STEP 4 — Push commits to GitHub"
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo ""

	CURRENT_BRANCH=$$(git rev-parse --abbrev-ref HEAD)
	AHEAD=$$(git rev-list origin/$${CURRENT_BRANCH}..HEAD --count 2>/dev/null || echo "?")
	echo "  Branch  : $${CURRENT_BRANCH}"
	echo "  Commits ahead of origin : $${AHEAD}"
	echo "  Will run:  git push origin $${CURRENT_BRANCH}"
	echo ""
	if confirm "Push commits to origin/$${CURRENT_BRANCH}?"; then
	  git push origin "$${CURRENT_BRANCH}"
	  echo "  ✔  Commits pushed."
	else
	  skip_step
	fi

	# ── 5. Push tag to GitHub ──────────────────────────────────────────────
	echo ""
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo "  STEP 5 — Push tag to GitHub"
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo ""

	REMOTE_TAG_EXISTS=false
	if git ls-remote --tags origin "refs/tags/$(TAG)" | grep -q "$(TAG)"; then
	  REMOTE_TAG_EXISTS=true
	fi

	if [[ "$$REMOTE_TAG_EXISTS" == "true" ]]; then
	  echo "  ⚠  Tag $(TAG) already exists on the remote."
	  echo "  Will run:  git push origin --force $(TAG)"
	  echo ""
	  if confirm "Force-push tag $(TAG) to GitHub (overwrites remote)?"; then
	    git push origin --force $(TAG)
	    echo "  ✔  Tag force-pushed."
	  else
	    skip_step
	  fi
	else
	  echo "  Will run:  git push origin $(TAG)"
	  echo ""
	  if confirm "Push tag $(TAG) to GitHub?"; then
	    git push origin $(TAG)
	    echo "  ✔  Tag pushed."
	  else
	    skip_step
	  fi
	fi

	# ── 6. Create GitHub release ───────────────────────────────────────────
	echo ""
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo "  STEP 6 — Create GitHub release"
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo ""

	if ! command -v gh &>/dev/null; then
	  echo "  ⚠  gh CLI not found — skipping GitHub release creation."
	  echo "     Install from https://cli.github.com/ and re-run."
	else
	  RELEASE_NOTES="## raidpy $(FULL_VER)"$$'\n\n'"Physics-based HF absorption and phase modeling framework."$$'\n\n'"### Installation"$$'\n\n'"```bash"$$'\n'"pip install raidpy==$(FULL_VER)"$$'\n'"```"$$'\n\n'"### Changelog"$$'\n\n'"- Version bump to $(FULL_VER)"
	  echo "  Will run:"
	  echo "    gh release create $(TAG) --title \"raidpy $(FULL_VER)\" --notes \"...\""
	  echo ""
	  if confirm "Create GitHub release $(TAG)?"; then
	    gh release create $(TAG) \
	        --title "raidpy $(FULL_VER)" \
	        --notes "$$RELEASE_NOTES"
	    echo "  ✔  GitHub release created."
	    echo "     $$(gh release view $(TAG) --json url -q .url 2>/dev/null || true)"
	  else
	    skip_step
	  fi
	fi

	# ── 7. Build distribution packages ────────────────────────────────────
	echo ""
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo "  STEP 7 — Build source distribution and wheel"
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo ""

	SKIP_BUILD=false
	if ! $(PYTHON) -m build --version &>/dev/null; then
	  echo "  ⚠  python -m build not found in active environment."
	  if confirm "Install 'build' now?"; then
	    $(PIP) install build
	    echo "  ✔  build installed."
	  else
	    echo "  ↳ Skipping build step."
	    SKIP_BUILD=true
	  fi
	fi

	if [[ "$$SKIP_BUILD" != "true" ]]; then
	  echo "  Will run:"
	  echo "    rm -rf dist/ build/ *.egg-info"
	  echo "    python -m build --sdist --wheel"
	  echo ""
	  echo "  Produces dist/raidpy-$(FULL_VER).tar.gz"
	  echo "           dist/raidpy-$(FULL_VER)-py3-none-any.whl"
	  echo ""
	  if confirm "Build distribution packages?"; then
	    rm -rf dist/ build/ raidpy.egg-info/ *.egg-info/
	    $(PYTHON) -m build --sdist --wheel
	    echo ""
	    echo "  ✔  Build complete. Artifacts:"
	    ls -lh dist/ | sed 's/^/    /'
	  else
	    skip_step
	  fi
	fi

	# ── 8. Upload to PyPI ──────────────────────────────────────────────────
	echo ""
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo "  STEP 8 — Upload to PyPI"
	echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	echo ""

	SKIP_TWINE=false
	if ! command -v twine &>/dev/null; then
	  echo "  ⚠  twine not found.  Will install with:  pip install --upgrade twine"
	  if confirm "Install twine now?"; then
	    $(PIP) install --upgrade twine
	    echo "  ✔  twine installed."
	  else
	    echo "  ↳ Skipping upload."
	    SKIP_TWINE=true
	  fi
	fi

	if [[ "$$SKIP_TWINE" != "true" ]]; then
	  echo "  Running pre-upload metadata check:  twine check dist/*"
	  if ! $(PYTHON) -m twine check dist/*; then
	    echo ""
	    echo "  ⚠  twine check failed — upgrading twine and retrying..."
	    if confirm "Upgrade twine and retry?"; then
	      $(PIP) install --upgrade twine
	      $(PYTHON) -m twine check dist/* || { echo "  ✗  Still failing — aborting."; SKIP_TWINE=true; }
	    else
	      SKIP_TWINE=true
	    fi
	  else
	    echo "  ✔  twine check passed."
	  fi
	fi

	if [[ "$$SKIP_TWINE" != "true" ]]; then
	  echo ""
	  echo "  Will run:  python -m twine upload dist/*"
	  echo "  (Set TWINE_USERNAME / TWINE_PASSWORD to skip the credential prompt.)"
	  echo ""
	  if confirm "Upload dist/* to PyPI?"; then
	    $(PYTHON) -m twine upload dist/*
	    echo "  ✔  Uploaded to PyPI."
	    echo "     https://pypi.org/project/raidpy/$(FULL_VER)/"
	  else
	    skip_step
	  fi
	fi

	# ── Done ───────────────────────────────────────────────────────────────
	echo ""
	echo "╔══════════════════════════════════════════════════════════════╗"
	echo "║  Release $(FULL_VER) complete.                             "
	echo "║  Tag    : $(TAG)                                            "
	echo "║  PyPI   : https://pypi.org/project/raidpy/$(FULL_VER)/    "
	echo "║  GitHub : https://github.com/shibaji7/raidpy/releases       "
	echo "╚══════════════════════════════════════════════════════════════╝"
	echo ""
