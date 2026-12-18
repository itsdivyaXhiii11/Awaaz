# Working on Awaaz

## Ownership
Every file has one owner, listed in [OWNERS.md](OWNERS.md) and enforced by `.github/CODEOWNERS`.

- Edit only the files you own.
- To change someone else's file, ask the owner. Describe the function and the change.
- Interfaces (function names, arguments, shapes) are changed only by their owner, who announces it a day ahead.

## Pull requests
- Work on your own branch, named after you and the task, for example `a/pair-builder`.
- Keep each pull request to one task and fill in the template.
- The owner of every changed file reviews it.

## Code style
- Python 3.10+, formatted and linted with Ruff (`ruff check .`).
- Add a short docstring to every public function, with its input and output shapes.

## Tests
Run `pytest` before opening a pull request. The tests in `tests/` check that every agreed interface exists.

## Large files and secrets
Do not add datasets, weights, API keys or audio longer than 10 seconds. Weights go on Hugging Face, linked from `ckpt/README.md`.
