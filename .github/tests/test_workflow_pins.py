#!/usr/bin/env python3
"""Reject mutable external action refs in .github/workflows.

A tag or branch ref (``actions/checkout@v4``) can be moved by its owner after
review. Pin third-party actions to a full 40-character commit SHA; keep the
human-readable version in a trailing comment so update PRs stay reviewable.
Local actions (``./...``) and Docker actions (``docker://...``) are exempt.
"""

import re
import unittest
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"
USES = re.compile(r"^\s*(?:-\s*)?uses:\s*(\S+)\s*(?:#.*)?$")
FULL_SHA = re.compile(r"[0-9a-f]{40}")


def find_unpinned(name: str, text: str) -> list[str]:
    problems: list[str] = []
    for number, line in enumerate(text.splitlines(), 1):
        match = USES.match(line)
        if not match:
            continue
        ref = match.group(1).strip("'\"")
        if ref.startswith("./") or ref.startswith("docker://"):
            continue
        if "@" not in ref:
            problems.append(f"{name}:{number}: {ref} has no ref")
            continue
        _, revision = ref.rsplit("@", 1)
        if not FULL_SHA.fullmatch(revision):
            problems.append(f"{name}:{number}: {ref} is not a full commit SHA")
    return problems


def permission_writes(text: str) -> list[str]:
    """Return every write-capable scope in any permissions mapping.

    Handles workflow-level and job-level blocks, inline comments, quoted values
    and the ``permissions: write-all`` shorthand. An absent block returns [].
    """
    lines = text.splitlines()
    block_key = re.compile(r"^(\s*)permissions:\s*(?:#.*)?$")
    inline_key = re.compile(r"^(\s*)permissions:\s*([A-Za-z-]+)\s*(?:#.*)?$")
    flow_key = re.compile(r"^(\s*)permissions:\s*\{([^}]*)\}\s*(?:#.*)?$")
    scope_line = re.compile(r"^(\s*)([A-Za-z0-9_-]+):\s*([^#\s]+)\s*(?:#.*)?$")
    writes: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        # Single-line flow mappings, e.g. `permissions: { contents: write }`.
        # A multi-line flow mapping is rare in workflows; the block form below
        # covers the normal shape.
        flow = flow_key.match(line)
        if flow:
            for item in flow.group(2).split(","):
                item = item.split("#", 1)[0]
                if ":" not in item:
                    continue
                name, value = item.split(":", 1)
                name = name.strip().strip("'\"")
                value = value.strip().strip("'\"")
                if value == "write":
                    writes.append(f"{len(flow.group(1))}: {name}: write")
            index += 1
            continue

        inline = inline_key.match(line)
        if inline and not block_key.match(line):
            value = inline.group(2).strip("'\"")
            if value == "write-all":
                writes.append(f"{len(inline.group(1))}: permissions: {value}")
            index += 1
            continue

        block = block_key.match(line)
        if not block:
            index += 1
            continue

        key_indent = len(block.group(1))
        index += 1
        while index < len(lines):
            child = lines[index]
            if not child.strip():
                index += 1
                continue
            child_indent = len(child) - len(child.lstrip())
            if child_indent <= key_indent:
                break
            scope = scope_line.match(child)
            if scope and scope.group(3).strip("'\"") == "write":
                writes.append(f"{child_indent}: {scope.group(2)}: write")
            index += 1
    return writes


class WorkflowPinTest(unittest.TestCase):
    def test_external_actions_use_full_commit_shas(self) -> None:
        problems: list[str] = []
        # Scan both workflow extensions: a future .yaml file must not bypass
        # the pin check.
        paths = sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])
        for path in paths:
            problems.extend(find_unpinned(path.name, path.read_text(encoding="utf-8")))
        self.assertEqual(problems, [], "\n".join(problems))

    def test_ci_pr_build_permissions_are_read_only(self) -> None:
        text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("permissions:", text, "ci.yml has no permissions block")
        writes = permission_writes(text)
        self.assertEqual(writes, [], f"ci.yml grants write access: {writes}")

    def test_permission_parser(self) -> None:
        self.assertEqual(
            permission_writes("permissions:\n  contents: read\njobs:\n"), []
        )
        self.assertTrue(
            permission_writes("permissions:\n  contents: write # comment\n")
        )
        self.assertTrue(
            permission_writes(
                "jobs:\n  build:\n    permissions:\n      contents: write\n"
            )
        )
        self.assertTrue(permission_writes("permissions: write-all\n"))
        self.assertEqual(permission_writes("permissions: read-all\n"), [])
        self.assertEqual(permission_writes("permissions: {}\n"), [])
        # Flow-style mappings are valid YAML and must be covered.
        self.assertTrue(permission_writes("permissions: { contents: write }\n"))
        self.assertTrue(
            permission_writes(
                "jobs:\n  build:\n    permissions: { contents: write, issues: read }\n"
            )
        )
        self.assertTrue(
            permission_writes("permissions: { contents: write } # comment\n")
        )
        self.assertEqual(permission_writes("permissions: { contents: read }\n"), [])
        self.assertEqual(permission_writes("permissions: {contents: read, issues: read}\n"), [])

    def test_detector(self) -> None:
        pinned = "a" * 40
        self.assertTrue(find_unpinned("x.yml", "      - uses: actions/checkout@v4\n"))
        self.assertTrue(find_unpinned("x.yml", "      - uses: actions/checkout\n"))
        self.assertFalse(
            find_unpinned("x.yml", f"      - uses: actions/checkout@{pinned} # v4\n")
        )
        self.assertFalse(find_unpinned("x.yml", "      - uses: ./local-action\n"))
        self.assertFalse(
            find_unpinned("x.yml", "      - uses: docker://alpine:3.20\n")
        )


if __name__ == "__main__":
    unittest.main()
