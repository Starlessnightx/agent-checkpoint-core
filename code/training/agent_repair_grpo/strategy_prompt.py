"""Shared guidance for generating actionable repair strategies."""

STRATEGY_GENERATION_INSTRUCTION = """\
Generate distinct repair strategies for a separate coding agent that will execute them.
Use the task, checkpoint, and supplied evidence to write a substantive instruction in
each strategy's `text` field. Make the intended behavior and observable completion
conditions clear, and give a useful investigation or repair direction grounded in the
available evidence. State uncertainty instead of presenting an unverified cause as
fact. Include only constraints that help avoid an incorrect or out-of-scope change.

Do not return a vague slogan, a rigid list of schema fields, or a full code patch.
Leave implementation details and shell commands to the coding agent. Strategies in
the same group should explore meaningfully different approaches rather than paraphrase
one another. Return the requested number of strategies and preserve the task's language.
"""
