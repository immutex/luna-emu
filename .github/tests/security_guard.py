#!/usr/bin/env python3
"""Supply-chain and Trojan-Source guard (formerly inline in ci.yml).

Rejects hidden bidirectional Unicode anywhere in the source tree, and
download/encoded-exec patterns in launchers, shell scripts, and build
scripts. Run from the repository root: python3 .github/tests/security_guard.py
"""

import os
import re
import sys

BIDI = re.compile(r"[\u202A-\u202E\u2066-\u2069\u200E\u200F\u061C]")
DROPPER = re.compile(
    r"(?i)(-EncodedCommand|\bDownloadString\b|\bDownloadFile\b|\bInvoke-WebRequest\b|\bInvoke-RestMethod\b|\bURLDownloadToFile\b|\bcertutil\b|\bbitsadmin\b)"
)

errors = []
scan_roots = ("crates", "apps", "docs/launchers", "linux", ".github")
for root in scan_roots:
    if not os.path.exists(root):
        continue
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            p = os.path.join(dirpath, fn).replace("\\", "/")
            try:
                with open(p, encoding="utf-8") as f:
                    text = f.read()
            except (UnicodeDecodeError, OSError):
                continue
            if BIDI.search(text):
                errors.append(f"::error file={p}::Hidden bidirectional Unicode character (Trojan-Source) detected.")
            if p.startswith(("docs/launchers/", "linux/")) or p.endswith("/build.rs") or p == "build.rs":
                m = DROPPER.search(text)
                if m:
                    errors.append(f"::error file={p}::Suspicious download/encoded-exec pattern detected: {m.group(0)}")

if errors:
    for e in errors:
        print(e)
    sys.exit(1)
print("Supply-chain and Trojan-Source security guard passed.")
