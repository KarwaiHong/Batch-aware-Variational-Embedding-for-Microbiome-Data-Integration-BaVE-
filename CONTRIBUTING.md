# Contributing

## Development setup
1. Create environment
   - `conda env create -f environment.yml`
   - `conda activate bave`

2. Install in editable mode
   - `pip install -e ".[dev]"`

3. Install hooks
   - `pre-commit install`

## Running tests
- `pytest`

## Style
- `ruff check .`
- `ruff format .`

## Pull requests
- Keep PRs focused
- Add/adjust tests for behavior changes
- Update changelog when user-visible changes occur
