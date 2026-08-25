"""Agent layer: router, planner, synthesizer, verifier, tool-using ReAct agent.

The orchestrator picks between them per question — see `orchestrator.py` for
the routing table and why choosing *not* to run an agent matters here.
"""
