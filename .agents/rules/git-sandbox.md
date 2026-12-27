---
trigger: always_on
description: Run git push outside the terminal sandbox
---

# Git Push Sandbox Override

Run `git push` directly with `BypassSandbox: true` (as a standalone command, no chaining) rather than trying sandboxed first: the sandbox blocks network access and `~/.ssh/so101_github`, so sandboxed `git push` always fails.
