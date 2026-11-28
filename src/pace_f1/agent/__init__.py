"""The race-strategy review agent (D-91, D-96): locked verdicts, tools, skills.

The simulator sets each call's grade and `verdict` locks it before any research
or outcome tool runs; the master agent only explains it or sends it to the
expert. `tools` are plain functions (the MCP server wraps them), each refusing
anything after the moment being judged.
"""
