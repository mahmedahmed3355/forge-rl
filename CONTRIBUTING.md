# Contributing

Thanks for helping. Issues and pull requests are welcome, in English or Arabic.

## Set up

```bash
git clone https://github.com/mahmedahmed3355/forge-rl && cd forge-rl
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" ruff mypy
```

## Before you open a pull request

```bash
ruff check .                      # lint
mypy                              # types
pytest -m "not docker and not slow"   # fast tests (no Docker, no GPU)
pytest -m docker                  # real containers (needs Docker)
pip install -e ".[train]" && pytest -m slow   # TRL training smoke test on CPU
pip install harbor && pytest tests/test_harbor_contract.py   # Harbor contract
```

CI runs all of these on every pull request.

## Guidelines

* Keep training and evaluation symmetric: anything that changes what the agent sees or how it is scored
  must go through `agent/tools.py`, `env/runtime.py` or `reward.py`, which both paths share.
* New task features follow the Harbor format; add the field to `docs/harbor-compatibility.md` and a case to
  `tests/test_harbor_contract.py`.
* New behaviour needs a test. Use the fakes in `tests/helpers.py` (no Docker, no GPU) where possible and a
  `docker`-marked test for anything that depends on real containers.
* Example tasks must stay valid: `forge validate` on `forge_rl/templates/examples` (oracle 1.0, no-op 0).
* User-facing changes go in `CHANGELOG.md`.

## Adding example or benchmark tasks

Each task needs a working `solution/solve.sh`, tests that compute expected values instead of hard-coding
them where possible, partial credit when the task has several requirements, and a `[metadata]` category.
Run `forge validate` and include its output in the pull request.
