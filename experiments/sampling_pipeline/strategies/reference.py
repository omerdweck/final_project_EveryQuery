"""``reference``: the original EveryQuery sampler, unchanged (the baseline).

Listing it, or listing no strategy at all, produces exactly the labels of
``EQ_generate_multitask_sequences`` with the same config (tested in tests/test_pipeline.py).
"""

from . import Strategy, register


@register("reference")
class Reference(Strategy):
    pass
