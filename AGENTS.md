# Agent instructions

Read [README.md](README.md) and [REPOSITORY_GUIDE.md](REPOSITORY_GUIDE.md) before changing this project. Follow any more specific instructions in the directory you edit.

- Confirm the repository, branch and working-tree state. Preserve unrelated local changes.
- Use the project’s declared tools and existing setup instructions. Keep changes focused on the requested behavior.
- Inspect relevant source and tests before editing. Run checks appropriate to the change and distinguish local results from live-service verification.
- Update affected docs and check their links. Preserve historical records, licensing and existing security policies.
- Never commit secrets or private user data. Use test fixtures and sandbox services when applicable.
- Do not create automations, schedules, external messages or permission changes without explicit authorization.

## Review guidelines

- Compare outputs with small deterministic fixtures and state numerical tolerances.
- Compare the change with the base branch and the project's documented behavior. Prioritize regressions, incorrect results, data loss, and changes that break existing callers.
- For each finding, cite the affected file and line, describe the input or condition that triggers it, and explain the impact. Suggest a focused fix or regression test. Skip style preferences and unrelated pre-existing issues.
- Check the changed behavior with a relevant test or example, including a failure case when applicable. State what you ran and what remains unverified.
- Apply the security review guidelines in [SECURITY.md](SECURITY.md). Keep sensitive details out of public review comments.
