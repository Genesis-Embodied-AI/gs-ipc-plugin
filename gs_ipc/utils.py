"""Shared utilities for the IPC plugin."""

from typing import Generic, TypeVar

T = TypeVar("T")


# FIXME: quadrants#1297 - container-alias detection walks unread host attributes on `@qd.data_oriented` arguments and
# freezes their initial object IDs on first launch, so replacing a dynamically grown buffer changes the alias key and
# triggers a full kernel recompilation. Store dynamically grown structs in this plain wrapper until fixed.
class DynamicSlot(Generic[T]):
    """Mutable host-side holder for dynamically grown Data structs owned by a `@qd.data_oriented` system."""

    __slots__ = ("value",)

    def __init__(self, value: T) -> None:
        self.value: T = value


# FIXME: quadrants#1040 - a tuple argument hides the ndarrays of its items, so store each item in a named
# attribute until tuple ndarray collection works. Attribute names include the class name so fastcache
# distinguishes distinct types at the same slot.
class HandlerGroup:
    """Base for `@qd.data_oriented` groups of polymorphic handlers passed as a single Quadrants template."""

    def __init__(self, *items) -> None:
        for item in items:
            if item is not None:
                self.add(item)

    def add(self, item) -> int:
        """Register a handler at build time (before first kernel launch) and return its slot index."""
        idx = len(self.items)
        setattr(self, f"slot_{idx}_{type(item).__name__}", item)
        return idx

    @property
    def items(self) -> tuple:
        return tuple(v for k, v in self.__dict__.items() if k.startswith("slot_"))

    @property
    def is_active(self) -> bool:
        return len(self.items) > 0
