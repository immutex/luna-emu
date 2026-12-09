# Fast safety net for review-driven changes: run after every step.
# Fails (exit 1) on compile errors, fmt drift, lib/bin clippy warnings, or test failures.
param([switch]$Full)
$ErrorActionPreference = "Continue"

Write-Host "== cargo check (all targets) =="
cargo check --workspace --all-targets
if ($LASTEXITCODE -ne 0) { Write-Host "CHECK FAILED"; exit 1 }

Write-Host "== fmt check =="
cargo fmt --all -- --check
if ($LASTEXITCODE -ne 0) { Write-Host "FMT FAILED (run: cargo fmt --all)"; exit 1 }

Write-Host "== clippy (lib/bins, warnings denied) =="
cargo clippy --workspace --lib --bins -- -D warnings
if ($LASTEXITCODE -ne 0) { Write-Host "CLIPPY FAILED"; exit 1 }

Write-Host "== tests =="
if ($Full) {
    cargo test --workspace
} else {
    cargo test --workspace --lib --tests
}
if ($LASTEXITCODE -ne 0) { Write-Host "TESTS FAILED"; exit 1 }

Write-Host "== targeted: shader opt digest + fence + sources =="
cargo test -p luna-shader --lib bitcode::opt 2>$null | Select-Object -Last 2
cargo test -p luna-gpu --lib fence 2>$null | Select-Object -Last 2
cargo test -p luna-shader --test sources 2>$null | Select-Object -Last 2
if ($LASTEXITCODE -ne 0) { Write-Host "TARGETED FAILED"; exit 1 }

Write-Host "VERIFY OK"
