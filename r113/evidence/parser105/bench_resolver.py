"""Benchmark only the incremental output check. Inputs must already be in memory."""
from time import perf_counter_ns
from random import Random
from resolver import resolve

def benchmark(rows):
    """rows contains (unresolved token, displayed (name,label) pairs) for each item.
    Return nanoseconds per pass, in input order. No parsing of the reference.
    """
    order=list(range(len(rows)))
    Random(2117).shuffle(order)
    for k in order:
        token,candidates=rows[k]
        resolve(token,candidates)
    output=[[] for _ in rows]
    for it in (order, order[::-1], order):
        for k in it:
            token,candidates=rows[k]
            ts=perf_counter_ns()
            y,state=resolve(token,candidates)
            dt=perf_counter_ns()-ts
            assert dt>0
            output[k].append(dt)
    return output
