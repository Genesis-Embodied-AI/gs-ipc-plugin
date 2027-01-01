# Guidelines for coding agents

Read these documents before you change code:

1. [CONTRIBUTING.md](CONTRIBUTING.md) of this repository.
2. [AGENTS.md](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/AGENTS.md) and
   [CODING_GUIDELINES.md](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/CODING_GUIDELINES.md) of
   Genesis World. Their rules on code, kernels, naming, comments and tests apply here.

If a rule of this repository contradicts a rule of Genesis World, follow the rule of this repository.

- Never edit the installed `genesis` package, and never replace its functions or attributes at runtime. If the plugin
  needs a change in the engine, stop and report it.
- Read the engine code at the installed version before you override a method or call an internal helper. Do not rely on
  memory for its interfaces.
- Run `pytest tests/` after a change.
