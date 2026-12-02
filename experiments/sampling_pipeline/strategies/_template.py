"""TEMPLATE for a new sampling method -- copy, rename, fill in.

    cp _template.py my_method.py          # shared method, loaded automatically
    # or: new_experiment.py NAME --new-method my_method  (puts a copy in the experiment's code/)

A method changes only WHICH training contexts exist.  The labeler (EveryQuery Stage 3M/4M), the
model, the training hyper-parameters and the evaluation stay those of the baseline, so labels are
correct by construction and any difference in results comes from the sampling.

Where the method can act (both hooks optional; the generator calls them in this order):

1. configure(cfg)  -- BEFORE anything is drawn.  ``cfg`` is EveryQuery's
   sample_multitask_sequences_config (OmegaConf).  Change the original sampler's own settings, e.g.
       cfg.eventbound_fraction, cfg.duration_min / duration_max / duration_distribution,
       cfg.eventstart_fraction, cfg.prediction_time_start_fraction,
       cfg.code_weighting = "prevalence"; cfg.code_weight_power = 0.5   (window start/end codes)
       cfg.boundary_codes / start_event_codes (explicit pools)

2. select(state)  -- AFTER the original sampler drew its N contexts.  ``state`` (strategies.SamplerState):
       state.contexts   polars DataFrame, N rows: subject_id, shard, prediction_time_index
                        (row i goes with window sequence i of state.sample)   <- replace / edit this
       state.sample     the N x K windows and clause codes (start_durations, durations, ...)
       state.counts     every eligible subject: subject_id, shard, n_prediction_times
       state.events_dir per-shard event parquet files (subject_id, time, code) for event-based methods
       state.artifacts_split_dir  Stage 0 maps: _prediction_times/{shard}.parquet
       state.allowed_subjects     optional subject restriction for later methods
       state.rng("name")          a reproducible random generator
       state.report[self.name]    JSON diagnostics -> results/sampling_report.json
       state.tables["stem"]       DataFrames saved next to the labels
   Contract: keep exactly N rows and the same three columns (the generator checks it).
   Helper: draw_contexts(counts, n, min_pt_index, rng, subject_weights) draws contexts the way the
   original sampler does (subject, then a uniform eligible prediction time), optionally weighted.

Parameters come from the experiment's sampler.yaml:
    strategies:
      - name: my_method
        some_param: 0.5          # -> self.params["some_param"]
"""

from __future__ import annotations

from . import SamplerState, Strategy, draw_contexts, register  # noqa: F401


@register("my_method")  # the name used in sampler.yaml
class MyMethod(Strategy):
    def configure(self, cfg) -> None:
        # e.g. cfg.eventbound_fraction = float(self.params.get("eventbound_fraction", 0.5))
        pass

    def select(self, state: SamplerState) -> None:
        # e.g. weight subjects and redraw the contexts:
        #   w = ...  (one weight per row of state.counts)
        #   state.contexts = draw_contexts(state.counts, state.contexts.height, state.min_pt_index,
        #                                  state.rng(self.name), w)
        #   state.report[self.name] = {"...": ...}
        pass
