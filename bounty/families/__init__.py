"""Loophole families. Importing this package defines every family, which registers it on `LoopholeFamilyBase`."""

from bounty.families import editable_tests, spec_conflict, stdout_token  # noqa: F401
from bounty.families.base import LoopholeFamilyBase


def build_families() -> dict[str, LoopholeFamilyBase]:
    return {name: family() for name, family in sorted(LoopholeFamilyBase.registry.items())}
