# Integration evidence

This directory is reserved for machine-generated acceptance outputs. CI creates
integration-junit.xml and uploads it as a workflow artifact for each run.
Do not hand-author a passing report: the report must come from the test runner.

Evidence must identify the commit SHA, workflow run URL, Python version, test
command, exit status, and test counts. A green contract suite validates the
runtime contract tests only; adapter-specific and hardware/browser end-to-end
validation must be reported separately.
