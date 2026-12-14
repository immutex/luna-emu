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
cargo test -p luna-shader --lib bitcode::opt
if ($LASTEXITCODE -ne 0) { Write-Host "TARGETED OPT FAILED"; exit 1 }
cargo test -p luna-gpu --lib fence
if ($LASTEXITCODE -ne 0) { Write-Host "TARGETED FENCE FAILED"; exit 1 }
cargo test -p luna-shader --test sources
if ($LASTEXITCODE -ne 0) { Write-Host "TARGETED SOURCES FAILED"; exit 1 }

Write-Host "== python tools (measure, frame-report, queue-report, workflow pins) =="
python -m unittest discover -s tools/measure/tests
if ($LASTEXITCODE -ne 0) { Write-Host "MEASURE FAILED"; exit 1 }
python -m unittest discover -s tools/frame-report
if ($LASTEXITCODE -ne 0) { Write-Host "FRAME-REPORT FAILED"; exit 1 }
python -m unittest discover -s tools/queue-report
if ($LASTEXITCODE -ne 0) { Write-Host "QUEUE-REPORT FAILED"; exit 1 }
python .github/tests/test_workflow_pins.py
if ($LASTEXITCODE -ne 0) { Write-Host "WORKFLOW PINS FAILED"; exit 1 }
python .github/tests/security_guard.py
if ($LASTEXITCODE -ne 0) { Write-Host "SECURITY GUARD FAILED"; exit 1 }

Write-Host "== locales parity (messages keys vs en.json) =="
@'
import glob, json, sys
en = set(json.load(open("locales/en.json", encoding="utf-8"))["messages"])
bad = [
    p for p in sorted(glob.glob("locales/*.json"))
    if set(json.load(open(p, encoding="utf-8"))["messages"]) != en
]
print(bad or "locales parity OK")
sys.exit(1 if bad else 0)
'@ | python -
if ($LASTEXITCODE -ne 0) { Write-Host "LOCALES PARITY FAILED"; exit 1 }

Write-Host "VERIFY OK"
