"""The cells a consumer can be served, split into training and held-out sets."""

from __future__ import annotations

from dataclasses import dataclass, field

from odtrta import domains as registry
from odtrta.document import Cell
from odtrta.framing import FRAMINGS


@dataclass(frozen=True)
class Accepts:
    """What a consumer declares before sampling (``next/interface.md``)."""

    modalities: frozenset[str] = frozenset({"text"})
    chat: bool = True  # takes documents with chat messages
    tools: bool = True  # takes tool-call turns
    max_chars: int | None = None  # longest document it takes, in characters
    domains: tuple[str, ...] | None = None  # only these, if given
    exclude_domains: frozenset[str] = field(default_factory=frozenset)


class CellSpace:
    def __init__(self, accepts: Accepts | None = None):
        self.accepts = accepts or Accepts()
        self.train: list[Cell] = []
        self.heldout_framing: list[Cell] = []  # held-out framing, trained level
        self.heldout_level: list[Cell] = []  # seen framing, held-out level
        self.versions: dict[str, int] = {}
        self._view_cost: dict[tuple[str, str], float] = {}
        a = self.accepts
        for domain in registry.all_domains():
            if a.domains is not None and domain.name not in a.domains:
                continue
            if domain.name in a.exclude_domains:
                continue
            self.versions[domain.name] = domain.version
            hold_f = set(domain.holdout.framings)
            hold_l = set(domain.holdout.levels)
            for task in domain.tasks.values():
                for view in domain.views.values():
                    if view.modality not in a.modalities:
                        continue
                    self._view_cost[(domain.name, view.name)] = view.cost
                    for framing in FRAMINGS.values():
                        if framing.needs_chat and not a.chat:
                            continue
                        if framing.needs_tools and not a.tools:
                            continue
                        if not framing.supports(task):
                            continue
                        for level in range(1, task.levels + 1):
                            cell = Cell(domain.name, task.name, level, view.name, framing.name)
                            if framing.name in hold_f and level not in hold_l:
                                self.heldout_framing.append(cell)
                            elif level in hold_l and framing.name not in hold_f:
                                self.heldout_level.append(cell)
                            elif framing.name not in hold_f and level not in hold_l:
                                self.train.append(cell)
        if not self.train:
            raise ValueError("no cells match what the consumer accepts")
        self._train_set = set(self.train)

    def is_train(self, cell: Cell) -> bool:
        return cell in self._train_set

    @property
    def tasks(self) -> list[str]:
        return sorted({task_key(c) for c in self.train})

    def cost(self, cell: Cell) -> float:
        return self._view_cost.get((cell.domain, cell.view), 1.0)

    def top_trained_level(self, cell: Cell) -> int:
        levels = [c.difficulty for c in self.train if c.domain == cell.domain and c.task == cell.task]
        return max(levels)


def task_key(cell: Cell) -> str:
    return f"{cell.domain}.{cell.task}"


def coordinates(cell: Cell) -> list[str]:
    """The shared coordinates a learner model gives parameters to: the task,
    the view, and each framing feature. Difficulty is handled separately."""
    framing = FRAMINGS[cell.framing]
    return [
        f"t:{cell.domain}.{cell.task}",
        f"v:{cell.domain}.{cell.view}",
        *(f"f:{feat}" for feat in framing.features),
    ]
