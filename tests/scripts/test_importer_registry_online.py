#!/usr/bin/env python3
"""Check reviewed release records and online importer pointer observations.

``docs/downstream/README.md`` requires every repository that publishes a
conformance job to carry ``.github/GNN.md`` recording what that job parses.
The offline gate cannot see origin, so ``check_online`` re-reads it. These
tests pin that behaviour with a stubbed ``gh``, so no network is touched:

- a row whose repository publishes the pointer reports nothing;
- a row whose repository lacks it reports one ``origin-pointer`` error;
- a row without a conformance job never asks for the pointer;
- a private row is skipped entirely;
- an unauthenticated ``gh`` degrades to the existing ``online-unavailable``
  warning instead of a false finding.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = REPO_ROOT / "scripts" / "check_importer_registry.py"
_spec = importlib.util.spec_from_file_location("check_importer_registry", _SCRIPT)
assert _spec is not None and _spec.loader is not None
check_importer_registry = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("check_importer_registry", check_importer_registry)
_spec.loader.exec_module(check_importer_registry)

COMMIT = "8f293d9ba810e6eda5c09842d9c7ed9ffa5f92c1"
ORIGIN_HEAD = "a" * 40
PIN = {
    "kind": "file",
    "path": ".github/gnn-pin.json",
    "tag": "v5.0.3",
    "commit": COMMIT,
    "schema": "gnn-importer-pin/v1",
}
PIN_BODY = '{"commit": "%s", "tag": "v5.0.3"}' % COMMIT
WORKFLOW_BODY = "jobs:\n  gnn-conformance:\n    name: gnn conformance (pinned)\n"


@pytest.mark.parametrize(
    ("field", "corruption", "expected"),
    [
        (None, None, None),
        ("upstream.repository", "Other/Project", "upstream-repository"),
        (
            "upstream.release_url",
            "https://example.invalid/release",
            "upstream-release-url",
        ),
        ("manifest.path", "../v5.0.3-source-manifest.json", "upstream-manifest-path"),
        (
            "manifest.path",
            "interop/../interop/v5.0.3-source-manifest.json",
            "upstream-manifest-path",
        ),
        (
            "manifest.url",
            "https://example.invalid/manifest.json",
            "upstream-manifest-url",
        ),
        ("manifest.url", "moving", "upstream-manifest-url"),
        ("manifest.url", "unreviewed-bundle", "upstream-release-docs"),
        ("manifest.sha256", "invalid", "upstream-manifest-digest"),
        ("manifest.sha256", "0" * 64, "upstream-manifest-digest"),
        ("content.schema", "other/v1", "upstream-manifest-schema"),
        ("content.repository", "Other/Project", "upstream-manifest-repository"),
        ("content.commit", "0" * 40, "upstream-manifest-commit"),
        ("untracked", None, "upstream-manifest-path"),
        ("missing", None, "upstream-manifest-path"),
    ],
)
def test_offline_release_binds_reviewed_manifest(
    tmp_path, monkeypatch, field, corruption, expected
):
    repository = check_importer_registry.UPSTREAM_REPOSITORY
    release_url = f"https://github.com/{repository}/releases/tag/v5.0.3"
    filename = "v5.0.3-source-manifest.json"
    url_prefix = f"https://raw.githubusercontent.com/{repository}"
    manifest_url = f"{url_prefix}/{'1' * 40}/{filename}"
    path = tmp_path / "interop" / filename
    path.parent.mkdir()
    content = {
        "schema": "gnn-importer-source/v1",
        "repository": repository,
        "commit": COMMIT,
    }
    if field and field.startswith("content."):
        content[field.split(".", 1)[1]] = corruption
    raw = json.dumps(content).encode()
    digest = hashlib.sha256(raw).hexdigest()
    path.write_bytes(raw)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    if field != "untracked":
        subprocess.run(["git", "add", str(path)], cwd=tmp_path, check=True)
    if field == "missing":
        path.unlink()

    prose = tmp_path / "README.md"
    prose.write_text(
        f"[Release]({release_url}) [Published manifest]({manifest_url}) "
        f"[Local manifest](../../interop/{filename}) `{digest}`\n"
    )
    manifest = {"path": f"interop/{filename}", "url": manifest_url, "sha256": digest}
    upstream = {
        "repository": repository,
        "tag": "v5.0.3",
        "commit": COMMIT,
        "release_url": release_url,
        "source_manifest": manifest,
    }
    if field == "manifest.url" and corruption == "moving":
        corruption = f"{url_prefix}/main/{filename}"
    if field == "manifest.url" and corruption == "unreviewed-bundle":
        corruption = f"{url_prefix}/{'2' * 40}/{filename}"
    if field and field.startswith("manifest."):
        manifest[field.split(".", 1)[1]] = corruption
    if field and field.startswith("upstream."):
        upstream[field.split(".", 1)[1]] = corruption

    monkeypatch.setattr(check_importer_registry, "ROOT", tmp_path)
    monkeypatch.setattr(check_importer_registry, "PROSE", prose)
    findings = check_importer_registry.Findings()
    check_importer_registry.check_upstream_release({"upstream": upstream}, findings)
    codes = {item["code"] for item in findings.items}
    if expected is None:
        assert not codes
    else:
        assert expected in codes, findings.items


def _row(
    repo: str, *, visibility: str = "public", conformance: bool = True
) -> Dict[str, Any]:
    return {
        "repo": repo,
        "visibility": visibility,
        "kind": "spec",
        "pin": dict(PIN),
        "specs": {"count": 1},
        "conformance": (
            {
                "workflow": ".github/workflows/ci.yml",
                "job": "gnn-conformance",
                "name": "gnn conformance (pinned)",
                "local_arm": (
                    "python -m gnn.importers check --repo . --require-pointer"
                ),
            }
            if conformance
            else None
        ),
    }


def _registry(*rows: Dict[str, Any]) -> Dict[str, Any]:
    return {"schema": "gnn-importer-registry/v1", "importers": list(rows)}


def _stub(
    monkeypatch, contents: Dict[str, str], *, archived: bool = False
) -> List[str]:
    """Install a ``gh`` stub; return the list it records requested URLs in."""
    seen: List[str] = []

    def _gh(*args: str) -> Optional[str]:
        if args[:2] == ("auth", "status"):
            return "logged in"
        if args[:2] == ("api", "graphql"):
            assert "select(.isPrivate == false)" in args[-1]
            seen.append(f"graphql:{args[5]}")
            return f"{ORIGIN_HEAD}\t{json.dumps(archived)}\n"
        url = args[1]
        seen.append(url)
        if url in contents:
            return contents[url]
        for suffix, body in contents.items():
            if url.endswith(f"{suffix}?ref={ORIGIN_HEAD}"):
                return body
        return None

    monkeypatch.setattr(check_importer_registry, "_gh", _gh)
    return seen


@pytest.mark.parametrize(
    ("declared", "observed", "expected"),
    [
        (None, False, "matched"),
        (True, True, "matched"),
        (None, True, "drift"),
        (True, False, "drift"),
    ],
)
def test_online_checks_public_archive_status(monkeypatch, declared, observed, expected):
    row = _row("Alpha", conformance=False)
    if declared is not None:
        row["archived"] = declared
    _stub(monkeypatch, {".github/gnn-pin.json": PIN_BODY}, archived=observed)
    findings = check_importer_registry.Findings()
    observations = check_importer_registry.check_online(_registry(row), findings)
    assert observations[0]["state"] == expected
    codes = [finding["code"] for finding in findings.items]
    assert codes == (["origin-archive-drift"] if expected == "drift" else [])


def test_offline_rejects_a_non_boolean_archive_marker():
    row = _row("Alpha")
    row.update(archived="true", evidence_categories=["source_pin"])
    registry = _registry(row)
    registry["upstream"] = {"tag": "v5.0.3", "commit": COMMIT}
    findings = check_importer_registry.Findings()
    check_importer_registry.check_schema(registry, findings)
    assert [finding["code"] for finding in findings.items] == ["row-archived"]


def test_online_reports_a_missing_pointer(monkeypatch) -> None:
    _stub(
        monkeypatch,
        {
            ".github/gnn-pin.json": PIN_BODY,
            ".github/workflows/ci.yml": WORKFLOW_BODY,
        },
    )
    findings = check_importer_registry.Findings()
    observations = check_importer_registry.check_online(
        _registry(_row("Alpha")), findings
    )
    assert observations == [
        {"repo": "Alpha", "revision": ORIGIN_HEAD, "state": "drift", "reason": None}
    ]
    pointer = [item for item in findings.items if item["code"] == "origin-pointer"]
    assert len(pointer) == 1, findings.items
    assert "Alpha" in pointer[0]["message"]


def test_online_accepts_a_published_pointer(monkeypatch) -> None:
    seen = _stub(
        monkeypatch,
        {
            ".github/gnn-pin.json": PIN_BODY,
            ".github/workflows/ci.yml": WORKFLOW_BODY,
            ".github/GNN.md": "# GNN conformance\n",
        },
    )
    findings = check_importer_registry.Findings()
    observations = check_importer_registry.check_online(
        _registry(_row("Alpha")), findings
    )
    assert observations == [
        {"repo": "Alpha", "revision": ORIGIN_HEAD, "state": "matched", "reason": None}
    ]
    base = "repos/ActiveInferenceInstitute/Alpha"
    assert seen == [
        "graphql:name=Alpha",
        f"{base}/contents/.github/gnn-pin.json?ref={ORIGIN_HEAD}",
        f"{base}/contents/.github/workflows/ci.yml?ref={ORIGIN_HEAD}",
        f"{base}/contents/.github/GNN.md?ref={ORIGIN_HEAD}",
    ]
    assert findings.items == []


@pytest.mark.parametrize(
    ("shape", "case", "expected"),
    [
        ("file", "match", None),
        ("owners", "match", None),
        ("sha256", "match", None),
        ("sha256", "empty-owner", None),
        ("owners", "unbound-registry", "origin-pin-drift"),
        ("owners", "wrong-commit", "origin-pin-drift"),
        ("owners", "conflicting-revision", "origin-pin-drift"),
        ("sha256", "wrong-party", "origin-pin-json"),
        ("sha256", "wrong-repository", "origin-pin-drift"),
        ("owners", "duplicate-revision", "origin-pin-json"),
        ("owners", "bad-hash", "origin-owner-manifest"),
        ("sha256", "missing-hashes", "origin-owner-manifest"),
        ("owners", "owner-missing", "origin-owner-file"),
        ("sha256", "owner-changed", "origin-owner-digest"),
        ("owners", "truncated-tree", "online-unavailable"),
    ],
)
def test_online_checks_pins_without_a_conformance_job(
    monkeypatch, shape, case, expected
) -> None:
    row = _row("Alpha", conformance=False)
    contents = {".github/gnn-pin.json": PIN_BODY}
    api = f"repos/{check_importer_registry.UPSTREAM_REPOSITORY}/git"
    tree_url = f"{api}/trees/{COMMIT}?recursive=1"
    blob = "b" * 40
    blob_url = f"{api}/blobs/{blob}"
    if shape != "file":
        row["pin"].update(kind="content-hash", tag=None, party="gnn")
        # Raw Git bytes include CRLF and bytes outside UTF-8.
        owner_bytes = b"" if case == "empty-owner" else b"\x00owner\r\n\xff"
        path = "src/gnn/owner.py"
        digest = hashlib.sha256(owner_bytes).hexdigest()
        revision_key = "commit" if shape == "owners" else "revision"
        source = {revision_key: COMMIT, shape: {path: digest}}
        if shape == "sha256":
            source["repository"] = check_importer_registry.UPSTREAM_REPOSITORY
        if case == "unbound-registry":
            row["pin"]["commit"] = None
        if case == "wrong-commit":
            source[revision_key] = "0" * 40
        if case == "conflicting-revision":
            source["revision"] = "0" * 40
        if case == "wrong-repository":
            source["repository"] = "different/gnn"
        if case == "bad-hash":
            source[shape][path] = "invalid digest"
        if case == "missing-hashes":
            del source[shape]
        pin_payload = {"fep_lean": {"commit": COMMIT}}
        pin_payload["other" if case == "wrong-party" else "gnn"] = source
        pin_text = json.dumps(pin_payload)
        if case == "duplicate-revision":
            pin_text = pin_text.replace(
                '"gnn": {', f'"gnn": {{"commit": "{COMMIT}", ', 1
            )
        contents[".github/gnn-pin.json"] = pin_text
        contents[tree_url] = json.dumps(
            {
                "truncated": case == "truncated-tree",
                "blobs": {} if case == "owner-missing" else {path: blob},
            }
        )
        observed_bytes = b"modified" if case == "owner-changed" else owner_bytes
        contents[blob_url] = base64.b64encode(observed_bytes).decode("ascii") + "\n"

    seen = _stub(monkeypatch, contents)
    findings = check_importer_registry.Findings()
    observations = check_importer_registry.check_online(_registry(row), findings)
    assert not any("/contents/.github/GNN.md?" in url for url in seen)
    assert [item["code"] for item in findings.items] == ([expected] if expected else [])
    if not expected:
        assert observations[0]["state"] == "matched"
        if shape != "file":
            assert seen[-2:] == [tree_url, blob_url]
    elif expected == "online-unavailable":
        assert observations[0]["state"] == "unavailable"
    else:
        assert observations[0]["state"] == "drift"


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        ("course/model.md", None),
        (["course/model.md"], None),
        ([], None),  # The reader discovers inputs locally.
        (["a.gnn.md", "b.gnn.md"], "origin-spec-count"),
        (["a.gnn.md", "a.gnn.md"], "origin-spec-files"),
        ([""], "origin-spec-files"),
        ([{}], "origin-spec-files"),
        (None, "origin-spec-files"),
    ],
)
def test_online_counts_declared_reader_inputs(monkeypatch, selection, expected):
    row = _row("Course", conformance=False)
    row["kind"] = "contract"
    payload = dict(json.loads(PIN_BODY), spec_files=selection)
    _stub(monkeypatch, {".github/gnn-pin.json": json.dumps(payload)})
    findings = check_importer_registry.Findings()
    observations = check_importer_registry.check_online(_registry(row), findings)
    assert [item["code"] for item in findings.items] == ([expected] if expected else [])
    assert observations[0]["state"] == ("drift" if expected else "matched")


@pytest.mark.parametrize("raw", ["[]", '{"spec_files":[],"spec_files":["other.md"]}'])
def test_online_file_pin_requires_one_unambiguous_object(monkeypatch, raw):
    row = _row("Course", conformance=False)
    _stub(monkeypatch, {".github/gnn-pin.json": raw})
    findings = check_importer_registry.Findings()
    check_importer_registry.check_online(_registry(row), findings)
    assert [item["code"] for item in findings.items] == ["origin-pin-json"]


def _visibility_stub(monkeypatch, answer: Optional[str]) -> List[Tuple[str, ...]]:
    """Install a ``gh`` stub that answers only the visibility probe."""
    calls: List[Tuple[str, ...]] = []

    def _gh(*args: str) -> Optional[str]:
        if args[:2] == ("auth", "status"):
            return "logged in"
        calls.append(args)
        assert args[:2] == ("api", "graphql")
        assert args[-1] == ".data.repository.isPrivate"
        return answer

    monkeypatch.setattr(check_importer_registry, "_gh", _gh)
    return calls


@pytest.mark.parametrize("answer", ["true\n", None, "null\n"])
def test_online_reads_only_visibility_for_a_private_row(monkeypatch, answer) -> None:
    calls = _visibility_stub(monkeypatch, answer)
    findings = check_importer_registry.Findings()
    observations = check_importer_registry.check_online(
        _registry(_row("Alpha", visibility="private")), findings
    )
    assert len(calls) == 1 and "name=Alpha" in calls[0]
    assert observations == []
    assert findings.items == []


def test_online_reports_a_private_row_that_became_public(monkeypatch) -> None:
    _visibility_stub(monkeypatch, "false\n")
    findings = check_importer_registry.Findings()
    check_importer_registry.check_online(
        _registry(_row("Alpha", visibility="private")), findings
    )
    assert [item["code"] for item in findings.items] == ["origin-visibility-drift"]
    assert findings.items[0]["level"] == "error"


def test_online_is_unavailable_without_gh(monkeypatch) -> None:
    monkeypatch.setattr(check_importer_registry, "_gh", lambda *args: None)
    findings = check_importer_registry.Findings()
    check_importer_registry.check_online(_registry(_row("Alpha")), findings)
    assert [item["code"] for item in findings.items] == ["online-unavailable"]


def test_online_degrades_a_transient_failure_to_a_warning(monkeypatch) -> None:
    """A 5xx or a timeout is not evidence that a file is missing."""

    contents_calls: List[str] = []

    def _gh(*args: str) -> Optional[str]:
        if args[:2] == ("auth", "status"):
            return "logged in"
        if args[:2] == ("api", "graphql"):
            return f"{ORIGIN_HEAD}\tfalse\n" if "name=Alpha" in args else ""
        contents_calls.append(args[1])
        raise check_importer_registry.GhError("HTTP 502 from api.github.com")

    monkeypatch.setattr(check_importer_registry, "_gh", _gh)
    findings = check_importer_registry.Findings()
    observations = check_importer_registry.check_online(
        _registry(_row("Alpha"), _row("Beta")), findings
    )
    assert observations == [
        {
            "repo": "Alpha",
            "revision": ORIGIN_HEAD,
            "state": "unavailable",
            "reason": "transport",
        },
        {
            "repo": "Beta",
            "revision": None,
            "state": "unavailable",
            "reason": "transport",
        },
    ]
    assert contents_calls == [
        f"repos/ActiveInferenceInstitute/Alpha/contents/.github/gnn-pin.json?ref={ORIGIN_HEAD}"
    ]
    assert [item["code"] for item in findings.items] == ["online-unavailable"] * 2
    assert findings.failed is False


def test_online_checks_the_job_and_pointer_for_a_dependency_pin(monkeypatch) -> None:
    """A dependency pin is read as text, and the job and pointer still run."""
    row = _row("Alpha")
    row["pin"] = {
        "kind": "dependency",
        "path": "pyproject.toml",
        "tag": "v5.0.3",
        "commit": COMMIT,
        "schema": "gnn-importer-pin/v1",
    }
    _stub(
        monkeypatch,
        {
            "pyproject.toml": (
                "generalized-notation-notation @ git+https://github.com/x/y@" + "0" * 40
            ),
            ".github/workflows/ci.yml": WORKFLOW_BODY,
        },
    )
    findings = check_importer_registry.Findings()
    check_importer_registry.check_online(_registry(row), findings)
    codes = [item["code"] for item in findings.items]
    assert "origin-pin-drift" in codes, findings.items
    assert "origin-pointer" in codes, findings.items
    assert "origin-job" not in codes, findings.items


def test_online_still_checks_the_job_and_pointer_without_the_pin_file(
    monkeypatch,
) -> None:
    """A missing pin is one finding; it must not hide the job and pointer."""
    _stub(monkeypatch, {".github/workflows/ci.yml": WORKFLOW_BODY})
    findings = check_importer_registry.Findings()
    check_importer_registry.check_online(_registry(_row("Alpha")), findings)
    codes = [item["code"] for item in findings.items]
    assert "origin-pin" in codes, findings.items
    assert "origin-pointer" in codes, findings.items


def test_auth_unavailable_covers_every_public_row(monkeypatch):
    monkeypatch.setattr(check_importer_registry, "_gh", lambda *args: None)
    findings = check_importer_registry.Findings()
    observations = check_importer_registry.check_online(
        _registry(_row("Alpha"), _row("Beta"), _row("Secret", visibility="private")),
        findings,
    )
    assert [o["repo"] for o in observations] == ["Alpha", "Beta"]
    assert all(
        o["state"] == "unavailable" and o["reason"] == "authentication"
        for o in observations
    )


def test_incomplete_observation_discards_partial_drift(monkeypatch):
    def gh(*args):
        if args[:2] == ("auth", "status"):
            return "ok"
        if args[:2] == ("api", "graphql"):
            return f"{ORIGIN_HEAD}\tfalse"
        if "gnn-pin.json" in args[1]:
            return '{"commit": "wrong", "tag": "wrong"}'
        raise check_importer_registry.GhError("unavailable", "permission")

    monkeypatch.setattr(check_importer_registry, "_gh", gh)
    findings = check_importer_registry.Findings()
    observations = check_importer_registry.check_online(
        _registry(_row("Alpha")), findings
    )
    assert not findings.failed
    assert observations[0]["reason"] == "permission"


def test_http_and_transport_failures_are_unavailable(monkeypatch):
    import subprocess

    for message, reason in [
        ("HTTP 401", "authentication"),
        ("HTTP 403", "permission"),
        ("HTTP 404", "http"),
        ("HTTP 502", "http"),
        ("connection reset", "transport"),
    ]:
        monkeypatch.setattr(
            check_importer_registry.subprocess,
            "run",
            lambda *a, message=message, **kw: subprocess.CompletedProcess(
                a, 1, "", message
            ),
        )
        try:
            check_importer_registry._gh("api", "test")
        except check_importer_registry.GhError as exc:
            assert exc.reason == reason
        else:
            raise AssertionError("failure accepted")


def test_category_schema_and_bidirectional_prose(monkeypatch, tmp_path):
    row = _row("Alpha")
    row["evidence_categories"] = ["source_pin", "conformance"]
    registry = _registry(row)
    registry["upstream"] = {"tag": "v5.0.3", "commit": COMMIT}
    findings = check_importer_registry.Findings()
    check_importer_registry.check_schema(registry, findings)
    assert not findings.failed
    prose = tmp_path / "README.md"
    prose.write_text("| [Alpha](alpha.md) | <!-- evidence_categories: source_pin -->\n")
    monkeypatch.setattr(check_importer_registry, "PROSE", prose)
    monkeypatch.setattr(
        check_importer_registry, "prose_repositories", lambda: {"Alpha"}
    )
    check_importer_registry.check_docs_parity(registry, findings)
    assert any(i["code"] == "docs-evidence-categories" for i in findings.items)
    for categories in [[], ["bogus"], ["source_pin", "source_pin"], [dict()]]:
        row["evidence_categories"] = categories
        findings = check_importer_registry.Findings()
        check_importer_registry.check_schema(registry, findings)
        assert any(i["code"] == "row-evidence-categories" for i in findings.items)


def test_spawn_and_timeout_failures_are_structured(monkeypatch):
    import subprocess

    for failure in [FileNotFoundError(), subprocess.TimeoutExpired(["gh"], 1)]:

        def fail(*args, failure=failure, **kwargs):
            raise failure

        monkeypatch.setattr(check_importer_registry.subprocess, "run", fail)
        try:
            check_importer_registry._gh("auth", "status")
        except check_importer_registry.GhError as exc:
            assert exc.reason == "transport"
        else:
            raise AssertionError("failed process was accepted")


def test_cli_distinguishes_unavailable_from_failed(monkeypatch, capsys):
    monkeypatch.setattr(
        check_importer_registry, "load_registry", lambda: _registry(_row("Alpha"))
    )
    for name in [
        "check_schema",
        "check_docs_parity",
        "check_pin_parity",
        "check_upstream_release",
        "check_workflow_groups",
    ]:
        monkeypatch.setattr(check_importer_registry, name, lambda *args: None)
    for state, code, status in [
        ("matched", 0, "passed"),
        ("unavailable", 2, "unavailable"),
        ("drift", 1, "failed"),
    ]:

        def online(registry, findings, state=state):
            if state == "drift":
                findings.error("origin-pin-drift", "declared pin differs")
            return [
                {
                    "repo": "Alpha",
                    "revision": ORIGIN_HEAD,
                    "state": state,
                    "reason": "http" if state == "unavailable" else None,
                }
            ]

        monkeypatch.setattr(check_importer_registry, "check_online", online)
        assert check_importer_registry.main(["--online", "--json"]) == code
        report = json.loads(capsys.readouterr().out)
        assert report["status"] == status
        assert report["ok"] == (state == "matched")
