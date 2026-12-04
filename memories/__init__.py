"""Back in Memories: turn phone videos of one place, filmed on different dates, into a 4D memory space.

Paradigm map (CLO 8):
  fp.py, frames.py, geometry.py, splat.py, facts.py, questions.py  -> pure functional core (data in, data out)
  stages.py, pipeline.py                                           -> functional composition of stages (Result values)
  effects.py, tools/                                               -> the thin imperative shell (subprocess, files, GPU)
  ../prolog/                                                       -> logic programming: memory search
  ../contrast/                                                     -> imperative / OOP versions, for comparison
"""
