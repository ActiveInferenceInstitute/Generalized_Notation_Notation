"""Keep the CI, installation and MCP bootstrap inputs attached to their actions."""

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


@pytest.mark.parametrize("name", ["ci", "installed-platforms", "mcp-audit"])
def test_setup_uv_inputs_belong_to_the_action(name: str) -> None:
    workflow = yaml.safe_load((WORKFLOWS / f"{name}.yml").read_text(encoding="utf-8"))
    setups = [
        step
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("uses", "").startswith("astral-sh/setup-uv@")
    ]
    assert setups
    for step in setups:
        assert step["with"]["version"]
        assert step["with"]["enable-cache"] is True
