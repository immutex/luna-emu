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

Write-Host "== clippy (all targets, warnings denied) =="
cargo clippy --workspace --all-targets -- -D warnings
if ($LASTEXITCODE -ne 0) { Write-Host "CLIPPY FAILED"; exit 1 }

Write-Host "== tests =="
if ($Full) {
    cargo test --workspace
} else {
    cargo test --workspace --all-targets
}
if ($LASTEXITCODE -ne 0) { Write-Host "TESTS FAILED"; exit 1 }

Write-Host "== targeted: shader opt digest + fence + sources =="
cargo test -p luna-shader --lib bitcode::opt 2>$null | Select-Object -Last 2
cargo test -p luna-gpu --lib fence 2>$null | Select-Object -Last 2
cargo test -p luna-shader --test sources 2>$null | Select-Object -Last 2
if ($LASTEXITCODE -ne 0) { Write-Host "TARGETED FAILED"; exit 1 }

Write-Host "== python tools (measure, frame-report, queue-report, workflow pins) =="
python -m unittest discover -s tools/measure/tests
if ($LASTEXITCODE -ne 0) { Write-Host "MEASURE FAILED"; exit 1 }
python -m unittest discover -s tools/frame-report
if ($LASTEXITCODE -ne 0) { Write-Host "FRAME-REPORT FAILED"; exit 1 }
python -m unittest discover -s tools/queue-report
if ($LASTEXITCODE -ne 0) { Write-Host "QUEUE-REPORT FAILED"; exit 1 }
python .github/tests/test_workflow_pins.py
if ($LASTEXITCODE -ne 0) { Write-Host "WORKFLOW PINS FAILED"; exit 1 }

Write-Host "VERIFY OK"
