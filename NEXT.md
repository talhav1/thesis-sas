# NEXT: the one task for Claude Code

**Status: NO APPROVED TASK**

Status is one of: `NO APPROVED TASK` · `APPROVED (date)` · `DONE, WAITING FOR REVIEW`.
Code starts only when it says `APPROVED`. Only Tal approves; the spec is written in the claude.ai Project.

## Task
- **Step:** –
- **Question:** –
- **What changes** (from which earlier step; everything else stays the same): –
- **Settings:** –
- **Expected result:** –
- **Checks and pass rules:** –
- **Deliver:** code, table, figure, checks table, note < 10 lines (`posterior_study/notes/`)
- **Not in this task:** –
- **Commit:** on a new branch, with a draft PR; do not merge

## How the loop works
1. **Project:** Tal and Claude agree on the task, fill in the section above and set `APPROVED`.
2. **Claude Code:** Tal says "do NEXT.md". Code does only this task, writes the note, sets `DONE, WAITING FOR REVIEW`, commits as the Commit line says, and stops.
3. **Project:** Tal says "review it". After approval: merge, update the plan and `Current_State.md`, and reset this file to `NO APPROVED TASK`.

If something in the task is unclear or a check fails in a way the task does not cover, Code stops and asks Tal.
