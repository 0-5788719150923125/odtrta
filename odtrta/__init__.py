"""odtrta: a dataset that is a program.

It samples scenes, shows them in a view, asks a task of them, computes the
answer by running a program, frames the result as a document, and steers
what it generates next by what the learner reports back. The design is in
``next/``.
"""

from odtrta.document import Cell, DocId, Document, Message, Part, Span
from odtrta.generate import build as rebuild
from odtrta.space import Accepts, CellSpace
from odtrta.stream import Stream

__version__ = "0.1.0"

__all__ = [
    "Accepts",
    "Cell",
    "CellSpace",
    "DocId",
    "Document",
    "Message",
    "Part",
    "Span",
    "Stream",
    "rebuild",
    "__version__",
]
