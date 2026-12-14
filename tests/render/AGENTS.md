# Render Tests Agent

## Overview
This directory owns pytest coverage for `src/gnn/render/`.

## Purpose
- Validate real renderer processors, framework emitters, CLI target behavior, and render-to-execute contracts.
- Keep tests aligned with `src/gnn/render/AGENTS.md` and the render module README.
- Do not place production implementation logic here.

## Verification
Use the [renderer setup](README.md#reproduce-the-renderer-tests) to check Julia and RxInfer before the suite.
Run `uv run --locked --extra dev --extra torch python -m pytest tests/render/ -q -rs`.
Keep the skip reasons with the results so that backend coverage is explicit.
