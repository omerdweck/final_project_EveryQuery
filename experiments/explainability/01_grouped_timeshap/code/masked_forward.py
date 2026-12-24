"""Forward pass of EQ-multitask with parts of the patient history removed (TimeSHAP masking).

``ConditionalMultitaskARModel`` requires a right-padded patient prefix (``code != PAD`` must be a
prefix mask), so a hidden event cannot be replaced by PAD in place.  It also runs with
``use_rope_time``: a token's position is its elapsed clinical hour, not its index.  Removing the
hidden tokens and compacting the rest therefore leaves every kept event at its original time,
which is the length-preserving masking the research plan asks for.

One more thing has to be held fixed.  The model places the query tokens at the hour of the *last
patient token*; if that event is hidden the query would move back in time.  ``masked_hidden``
pins the query to the hour of the last real token of the *full* history, so only the evidence
changes, never the prediction time.  With every token kept the result equals
``model.window_hidden_states`` exactly (tested).

Everything downstream works on the window hidden state ``h`` (``H`` = 384): every code's logit is
``h @ W[c] + bias[c]``, so Shapley values computed for ``h`` give the attribution of every code.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from every_query.model.conditional_multitask_ar_model import TOKENS_PER_WINDOW, TYPE_PATIENT
from every_query.model.ontology_embedding import OntologyEmbedding


@dataclass
class Row:
    """One patient context and its query, on the model's device.

    ``code`` / ``time_pos`` hold only the real history tokens (no PAD), ``(S,)``.  The query fields
    are ``(K,)`` (``condition_*`` ``(K-1,)``), as in ``MultitaskBoundaryBatch``.
    """

    code: torch.Tensor
    time_pos: torch.Tensor
    q_durations: torch.Tensor
    q_bound_codes: torch.Tensor
    q_start_durations: torch.Tensor
    q_start_codes: torch.Tensor
    condition_codes: torch.Tensor
    condition_answers: torch.Tensor

    @property
    def n_tokens(self) -> int:
        return int(self.code.shape[0])

    @property
    def query_hour(self) -> int:
        return int(self.time_pos[-1]) if self.n_tokens else 0


def row_from_batch(batch, i: int, horizon_days: float | None = None) -> Row:
    """Row ``i`` of a ``MultitaskBoundaryBatch``.

    With ``horizon_days`` the query is replaced by one duration window ``(t0, t0 + horizon]``
    (``K = 1``), the query used to explain the all-vocabulary panel.  Otherwise the row's own
    windows are kept.
    """
    real = batch.code[i] != batch.PAD_INDEX
    code = batch.code[i][real]
    time_pos = batch.time_pos_ids[i][real]
    dev = code.device
    if horizon_days is not None:
        return Row(
            code=code,
            time_pos=time_pos,
            q_durations=torch.tensor([float(horizon_days)], device=dev),
            q_bound_codes=torch.zeros(1, dtype=torch.long, device=dev),
            q_start_durations=torch.zeros(1, device=dev),
            q_start_codes=torch.zeros(1, dtype=torch.long, device=dev),
            condition_codes=torch.zeros(0, dtype=torch.long, device=dev),
            condition_answers=torch.zeros(0, dtype=torch.bool, device=dev),
        )
    return Row(
        code=code,
        time_pos=time_pos,
        q_durations=batch.q_durations[i],
        q_bound_codes=batch.q_bound_codes[i],
        q_start_durations=batch.q_start_durations[i],
        q_start_codes=batch.q_start_codes[i],
        condition_codes=batch.condition_codes[i],
        condition_answers=batch.condition_answers[i],
    )


class _QueryBatch:
    """The query fields ``_query_tokens`` reads, repeated ``M`` times."""

    def __init__(self, row: Row, M: int):
        self.q_durations = row.q_durations.unsqueeze(0).expand(M, -1)
        self.q_bound_codes = row.q_bound_codes.unsqueeze(0).expand(M, -1)
        self.q_start_durations = row.q_start_durations.unsqueeze(0).expand(M, -1)
        self.q_start_codes = row.q_start_codes.unsqueeze(0).expand(M, -1)
        self.condition_codes = row.condition_codes.unsqueeze(0).expand(M, -1)
        self.condition_answers = row.condition_answers.unsqueeze(0).expand(M, -1)
        self.q_mask = torch.ones(M, row.q_durations.shape[0], dtype=torch.bool, device=row.code.device)


@torch.no_grad()
def masked_hidden(model, row: Row, keep: torch.Tensor, window: int = 0) -> torch.Tensor:
    """Hidden state of query window ``window`` for each coalition.

    Args:
        model: ``ConditionalMultitaskARModel`` (eval mode, ``use_rope_time``).
        row: the explained context.
        keep: ``(M, S)`` bool, True = the history token is present in that coalition.
        window: which window's hidden state to return.

    Returns:
        ``(M, H)`` float32.
    """
    if not model.use_rope_time:
        raise ValueError("masked_hidden relies on rope-time positions (use_rope_time=True)")
    M, S = keep.shape
    if S != row.n_tokens:
        raise ValueError(f"keep has {S} columns but the row has {row.n_tokens} tokens")
    dev = row.code.device
    keep = keep.to(dev)
    emb = model.HF_model.get_input_embeddings()
    if isinstance(emb, OntologyEmbedding):
        emb.clear_cache()

    # Compact: kept tokens first, in their original order (stable sort on "dropped").
    order = torch.sort((~keep).to(torch.int8), dim=1, stable=True).indices
    n_keep = keep.sum(dim=1)
    pos_idx = torch.arange(S, device=dev).unsqueeze(0)
    present = pos_idx < n_keep.unsqueeze(1)
    code = row.code[order] * present
    time_pos = row.time_pos[order] * present

    qb = _QueryBatch(row, M)
    n_windows = row.q_durations.shape[0]
    n_query = TOKENS_PER_WINDOW * n_windows - 2
    total = S + n_query

    patient_emb = emb(code) + model.token_type_embed.weight[TYPE_PATIENT]
    patient_emb = patient_emb * present.unsqueeze(-1).to(patient_emb.dtype)
    query_tokens = model._query_tokens(qb).to(patient_emb.dtype)
    H = patient_emb.shape[-1]

    query_positions = n_keep.unsqueeze(1) + torch.arange(n_query, device=dev).unsqueeze(0)
    inputs = torch.zeros(M, total, H, dtype=patient_emb.dtype, device=dev)
    inputs[:, :S] = patient_emb
    inputs.scatter_(1, query_positions.unsqueeze(-1).expand(-1, -1, H), query_tokens)

    attn = torch.zeros(M, total, dtype=torch.long, device=dev)
    attn[:, :S] = present.long()
    attn.scatter_(1, query_positions, torch.ones_like(query_positions))

    position_ids = torch.zeros(M, total, dtype=torch.long, device=dev)
    position_ids[:, :S] = time_pos
    position_ids.scatter_(1, query_positions, torch.full_like(query_positions, row.query_hour))

    hidden = model.HF_model(
        inputs_embeds=inputs, attention_mask=attn, position_ids=position_ids, use_cache=False
    ).last_hidden_state
    w_pos = (n_keep + TOKENS_PER_WINDOW * window).view(M, 1, 1).expand(-1, 1, H)
    return hidden.gather(1, w_pos).squeeze(1).float()


def readout(model, V: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(W, b)``: logit of code ``c`` = ``h @ W[c] + b[c]`` (leaf codes ``[0, V)`` by default)."""
    emb = model.HF_model.get_input_embeddings()
    if isinstance(emb, OntologyEmbedding):
        emb.clear_cache()
    with torch.no_grad():
        W = model._readout_weight().detach().float()
        b = model.code_bias.detach().float()
    if V is not None:
        W, b = W[:V], b[:V]
    return W, b


def batched_hidden(model, row: Row, keep: torch.Tensor, chunk: int = 512, amp: bool = True,
                   window: int = 0) -> torch.Tensor:
    """``masked_hidden`` of window ``window`` over many coalitions, ``chunk`` at a time (bf16 autocast on CUDA)."""
    out = []
    dev = row.code.device
    for s in range(0, keep.shape[0], chunk):
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            out.append(masked_hidden(model, row, keep[s : s + chunk], window=window))
    return torch.cat(out)
