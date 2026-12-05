# Splitting Crates

At this time, only core maintainers may split a crate that is over or
near its line limit.

Follow this prompt to prepare a refactoring PR, tagging @mmastrac and
clearly describing your refactoring approach and how you have carefully
considered how this is a cleanup and not a naive code move:

------

<crate> is over the crate-lines limit. Do not split it mechanically.
Look for real cleanup: code that should not exist, or should exist once.

1. Audit first, read-only. Run three audits in parallel: source, tests,
   and structure. Each one looks for:
   - the same logic written several times (say what one helper, table
     or macro replaces it, and which existing helper it should already use)
   - dead, superseded and test-only code (prove it with a workspace grep)
   - code that copies another crate, or belongs in one (check the
     dependency direction)
   - tests dominated by other tests, per-file fixture builders, tests
     that can skip silently
   - AGENTS.md rule breaks: silent defaults, arbitrary limits, constants
     that should be knobs
   - bugs
   Each finding has file:line for every copy, the replacement, net lines,
   risk, and confidence. Compare line by line before calling two things
   the same.

2. Check the top findings in the code yourself before you report them.
   Say which ones you confirmed and which you did not.

3. Report slices with lines saved and risk. Separate what needs my
   decision from what does not. Stop here and wait for me to pick.

4. Bugs go first, in their own PR. Confirm each with a failing test
   before fixing it.

5. Then one slice per PR against main, no stacking. No behaviour change
   in a cleanup slice. A second reviewer reads each diff for behaviour
   changes. Prove equivalence with something stronger than unit tests
   (identical kernel images, identical rule sets, a real model load on
   a box).

6. Only split the crate if it is still over the limit after all of that,
   and then split by dependency, not by size.
