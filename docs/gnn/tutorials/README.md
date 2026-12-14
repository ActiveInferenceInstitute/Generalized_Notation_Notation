# GNN Tutorials Documentation

**Software version**: [package metadata](../../../pyproject.toml)
**Last Updated**: 2026-12-13
**Status**: Maintained
**Scope**: Maintained tutorials. See [framework implementations](../implementations/README.md) and the repository test commands for current evidence.

This directory contains documentation and references for the Tutorials domain of Generalized Notation Notation (GNN).

## Available Documents

- **[GNN Examples and Model Progression](gnn_examples_doc.md)**
- **[GNN Quick Start Tutorial](quickstart_tutorial.md)**

The two introductory tutorials build a **discrete categorical** model first (`A`/`B`/`C`/`D`
keys). For the **continuous linear-Gaussian** kind (`F`/`H`/`Q`/`R`,
optionally closed-loop `goal_mean`/`control_gain`), the examples guide has a
dedicated section and runnable exemplars live under
[`input/gnn_files/continuous/`](../../../input/gnn_files/continuous/).

### From Gaussian measurements to predictive objectives

[Three free-energy questions about one Gaussian sensor](gaussian_functionals.md)
uses one measurement to compute a posterior and then asks two prospective
questions. Derive the optimal future distribution and check which answers
change when the sensor reports in different units.

## Navigation

- [← Back to GNN Main Index](../README.md)
- [← Back to Master START_HERE](../../START_HERE.md)

---
*GNN: A text-based language for Active Inference generative models.*
