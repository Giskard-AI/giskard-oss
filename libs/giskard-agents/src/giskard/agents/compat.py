"""Annotation/``isinstance`` aliases spanning the legacy and any-llm paths.

Currently each alias holds only the legacy member; the any-llm member is added
when that path lands. Never import any-llm at module level here.
"""

from .chat import LegacyChat
from .generators import LegacyBaseGenerator

# shortcut: single-member "unions" are plain aliases; switch to `A | B` once the new path exists.
Chat = LegacyChat
BaseGenerator = LegacyBaseGenerator

__all__ = ["Chat", "BaseGenerator"]
