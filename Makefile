.PHONY: dev test lint fmt

# Instaliraj ovisnosti i yamb_env u .venv; uv (preko maturina) ponovno gradi
# Rust modul u release načinu kad se promijeni Rust kod (vidi [tool.uv] cache-keys)
dev:
	uv sync

# Svi testovi: Rust + Python
test:
	cargo test --workspace
	cargo llvm-cov --package yamb-core --fail-under-lines 95
	uv run pytest --cov=yamb_env --cov-report=term-missing --cov-fail-under=80

# Format i lint bez mijenjanja datoteka
lint:
	cargo fmt --all --check
	cargo clippy --workspace --all-targets -- -D warnings
	uv run ruff check
	uv run ruff format --check
	uv run mypy

# Automatski formatiraj kod
fmt:
	cargo fmt --all
	uv run ruff format
	uv run ruff check --fix
