"""Training package.

Deliberately exports nothing. Its entry points are the specific names call sites
already know from the module they need -- ``trainer.Trainer``,
``dataset.PackedTokenDataset``, ``checkpoint.CheckpointManager`` -- adding a
re-export list here only creates a second place to keep in sync.

Note that this file exists for consistency with :mod:`model`, :mod:`evaluation`, and
:mod:`llm`, not because of exported names. Without it, Python still treats this
package as an implicit namespace package, but tools that read ``__init__.py`` instead
of the import system (packaging, plugin coverage, mypy ``--strict`` package
detection) do not, and a package that behaves differently depending on how it is
read is not something anyone can rely on.
"""
