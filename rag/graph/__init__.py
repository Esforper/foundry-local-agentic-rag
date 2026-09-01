"""The agent layer: a LangGraph state graph over three LangChain tools.

`RegulationAgent` is the only thing outside this package needs — it builds the
graph, runs it, and returns `{answer, sources, trace}` whether it was streamed
or awaited.
"""
from .agent import RegulationAgent, sources_of

__all__ = ["RegulationAgent", "sources_of"]
