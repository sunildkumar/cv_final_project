# Per-PR Agent Logs

Every PR must include one new Markdown log in this folder, including documentation
changes and human-only work. These records are the source material for the Agent
Track appendix to the final report.

## Naming

- Filename: `YYYY-MM-DD-topic-one-topic-two.md`.
- First-line title: `# YYYY-MM-DD — Topic one; Topic two`.
- Use the log's creation date in America/New_York. Keep that date throughout
  revisions to the same PR, even if the PR spans multiple days.
- Use concise, lowercase, hyphenated filename topics that describe the PR. The
  title must use the same date and describe the same topics in readable form.
- Use a distinct topic slug if another PR already used that filename.

Example: `2026-10-06-uv-pytest-ci-agent-workflow.md` titled
`# 2026-10-06 — uv; pytest CI; Agent workflow`.

## Workflow

Create the log with the PR's changes and link it in the PR description. Fill it
with actual evidence, then update that same file as the PR develops or CI runs.
Each subsequent PR adds its own file. Keep earlier PR logs as historical records;
do not append unrelated work to them. This README is guidance, not a PR log.

Focus on agent failures, human diagnosis, and how correctness was established.
Automated checks are not human review or proof of model quality. Say explicitly
when no agent was used, no failure was observed, or a check has not run.

## Template

```markdown
# YYYY-MM-DD — Topic one; Topic two

PR: link to the pull request (add once it exists)

## Work and tooling

What changed, which tools/models were used, and how work was divided between
humans and agents. If no agent was used, state that.

## Agent failures and corrections

Concrete bugs, false claims, incorrect approaches, and how they were corrected.
If no failure was observed, state that; do not invent one.

## Human diagnosis and implementation

What teammates diagnosed, implemented, or reviewed by hand. If none is recorded
yet, state that explicitly.

## Verification and evidence

Commands, outcomes, CI/experiment links, and relevant environment details.
Distinguish completed checks from planned checks and automated from human checks.

## Remaining limitations

Unverified behavior, open questions, and limits of the evidence.
```
