# Dependency Visualization Guide

As a Python project grows, it helps to visualize how scripts, modules, and functions depend on one another.

## 1. pydeps
Best for module- and import-level dependency diagrams.

### Install
```bash
conda install -c conda-forge graphviz
pip install pydeps
```

### Example
```bash
pydeps run.py --max-bacon=2
```

This creates a dependency graph showing how the project modules connect.

## 2. code2flow
Best for function-call flowcharts.

### Install
```bash
pip install code2flow
```

### Example
```bash
code2flow *.py -o project_flowchart.png
```

This is useful when you want to trace which functions call other functions across the codebase.

## 3. VS Code built-in tools
Useful for interactive exploration without generating static images.

- Use Call Hierarchy: Shift + Alt + H
- Install the VS Code extension "Python Dependency Graph" for an interactive dependency map inside the editor.

## Recommended starting point for this repository
For this project, a good first step is:

```bash
pydeps run.py --max-bacon=2
```

That will show the relationship between the workflow, solver, plotting, and topography modules.
