# third_party/

Empty on purpose. Anthropic's `jacobian-lens` (`jlens`) is a "reference
implementation, not accepting contributions," installed via a pinned git
commit (see the `jlens` extra in `pyproject.toml`) rather than vendored here.

If the upstream repository (`github.com/anthropics/jacobian-lens`) is ever
deleted, renamed, or otherwise becomes unavailable, vendor a copy of the
pinned commit into `third_party/jacobian-lens/` (preserving its Apache-2.0
`LICENSE` file) and switch the `jlens` extra in `pyproject.toml` to a local
path dependency instead of a git URL.
