# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen4 text model and the validated FSDP2 expert execution paths."""

import base64
import json
import math
from collections import defaultdict
from functools import partial
from types import MethodType

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

from evaluate import answer
from mxfp8 import MXFP8, OrderedDispatch, Projection, buckets

REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
OPTIONS = {"max_tokens": 8}


def native_linear(x, weight):
    import torch_npu

    qx, sx = torch_npu.npu_dynamic_mx_quant(x.contiguous(), dst_type=torch.float8_e4m3fn)
    packed_type = torch_npu.float4_e2m1fn_x2
    qw, sw = torch_npu.npu_dynamic_mx_quant(weight.contiguous(), dst_type=packed_type)
    return torch_npu.npu_quant_matmul(
        qx, qw.transpose(-1, -2), sw.transpose(-3, -2), pertoken_scale=sx,
        scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16, group_sizes=[0, 0, 32], x2_dtype=packed_type,
    )


class RoutedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, mode):
        x, weight = x.bfloat16(), weight.bfloat16()
        ctx.save_for_backward(x, weight)
        if mode == "bf16":
            return F.linear(x, weight)
        return native_linear(F.pad(x, (0, 0, 0, (-len(x)) % 16)), weight)[:len(x)]

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.bfloat16()
        dx = grad @ weight if ctx.needs_input_grad[0] else None
        dw = grad.T @ x if ctx.needs_input_grad[1] else None
        return dx, dw, None


class FullQwen4(nn.Module):
    def __init__(self, config, mode):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = Qwen4MoeTextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mx8 = MXFP8() if mode == "mxfp8" else None
        for layer in self.model.language_model.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
            experts = layer.mlp.experts
            experts.low_precision = mode
            experts.mx8 = self.mx8
            experts.forward = MethodType(routed_forward, experts)
            experts.fixed_order_reduce = True

    def forward(self, input_ids, attention_mask, select):
        hidden = self.model.language_model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
        ).last_hidden_state
        return self.lm_head(hidden[select])


@torch.no_grad()
def load_prepared(work, model, table_key, ple, rank, world, projected):
    by_file = defaultdict(list)
    index = json.loads((work / "model.safetensors.index.json").read_bytes())["weight_map"]
    state = model.state_dict()
    experts = {key for key in state
               if key.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj"))}
    external = experts if projected is not None else set()
    if set(state) - external - set(index) or set(index) - set(state):
        raise ValueError("Prepared checkpoint differs from the Qwen4 text model")
    for key, shard in index.items():
        if key not in external:
            by_file[shard].append(key)
    for shard, names in sorted(by_file.items()):
        with safe_open(work / shard, framework="pt", device="cpu") as weights:
            for key in names:
                if key == table_key:
                    destination = ple.weight
                    section = slice(ple.offset, ple.offset + ple.rows)
                else:
                    destination, section = local_view(state[key], rank, world)
                view = weights.get_slice(key)
                if list(view.get_shape()) != list(state[key].shape) and key != table_key:
                    raise ValueError(f"Shape mismatch in {key}")
                source = weights.get_tensor(key) if section is None else view[section]
                destination.copy_(source)
    if projected is not None:
        for key in sorted(experts):
            destination, section = local_view(state[key], rank, world)
            source = projected(key, section)
            if source.shape != destination.shape or source.dtype != torch.bfloat16:
                raise ValueError(f"Invalid VQ4 expert shard for {key}")
            destination.copy_(source)


def make_model(weights, mode, device, rank, world, projected=None):
    receipt = json.loads((weights / "qwen4_training_weights.json").read_bytes())
    if receipt["revision"] != REVISION:
        raise ValueError("Expected the pinned Qwen4 weight revision")
    config = Qwen4MoeConfig.from_pretrained(weights, local_files_only=True).text_config
    config._attn_implementation = config._experts_implementation = "eager"
    config.use_cache = False
    with torch.device("meta"):
        model = FullQwen4(config, mode)
    core = model.model.language_model
    (layer, holder), = [(i, block.ple.ple_embedding) for i, block in enumerate(core.layers) if block.ple is not None]
    ple = CpuVocabShard(holder.ngram_embedding, rank, world, device, True)
    holder.ngram_embedding = ple
    name = f"model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.weight"
    mesh = init_device_mesh("npu", (world,))
    mixed = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)
    fsdp = partial(fully_shard, mesh=mesh, mp_policy=mixed, reshard_after_forward=True, ignored_params={ple.weight})
    fsdp(core.embed_tokens)
    full_precision = set()
    for block in core.layers:
        if mode == "mxfp8":
            # Quantize directly from the FP32 master. The parent casts its own weights to BF16.
            experts = block.mlp.experts
            params = set(experts.parameters())
            full_precision.update(params)
            policy = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32, cast_forward_inputs=False)
            fully_shard(experts, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
            fsdp(block, ignored_params={ple.weight} | params)
        else:
            fsdp(block)
    fsdp(model.lm_head)
    fsdp(model, ignored_params={ple.weight} | full_precision)
    table = ple._parameters.pop("weight")
    try:
        model.to_empty(device=device)
    finally:
        ple.register_parameter("weight", table)
    with torch.device(device):
        rope = core.rotary_emb
        rope.inv_freq, rope.attention_scaling = rope.compute_default_rope_parameters(rope.config, device=device)
        rope.original_inv_freq = rope.inv_freq.clone()
    load_prepared(weights, model, name, ple, rank, world, projected)
    return model, ple


def routed_forward(experts, hidden, indices, weights):
    routes = indices.reshape(-1)
    counts = torch.bincount(routes.cpu(), minlength=experts.num_experts).tolist()
    active = [expert for expert, count in enumerate(counts) if count]
    if not active:
        return torch.zeros_like(hidden)
    order = torch.argsort(routes, stable=True)
    token_ids = order // indices.shape[-1]
    if experts.mx8 is not None and experts.mx8.ordered_input_grad:
        ordered = OrderedDispatch.apply(hidden, order, indices.shape[-1])
    else:
        ordered = hidden.index_select(0, token_ids)
    if experts.mx8 is not None or experts.gate_up_proj.requires_grad:
        active_tensor = indices.new_tensor(active)
        gate_up = experts.gate_up_proj.index_select(0, active_tensor)
        down = experts.down_proj.index_select(0, active_tensor)
    else:
        gate_up = experts.gate_up_proj
        down = experts.down_proj
    if experts.mx8 is not None:
        groups = list(buckets([counts[i] for i in active], hidden.device))
        gate, up = Projection.apply(ordered, gate_up, groups, experts.mx8).chunk(2, -1)
        output = Projection.apply(experts.act_fn(gate) * up, down, groups, experts.mx8)
    else:
        start, outputs = 0, []
        for pos, expert in enumerate(active):
            end = start + counts[expert]
            weight_index = pos if experts.gate_up_proj.requires_grad else expert
            gate, up = RoutedProjection.apply(ordered[start:end], gate_up[weight_index], experts.low_precision).chunk(2, -1)
            outputs.append(RoutedProjection.apply(experts.act_fn(gate) * up, down[weight_index], experts.low_precision))
            start = end
        output = torch.cat(outputs)
    combined = output * weights.reshape(-1)[order, None]
    if getattr(experts, "fixed_order_reduce", False):
        ordered = torch.empty_like(combined).index_copy(0, order, combined)
        return ordered.reshape(hidden.shape[0], indices.shape[-1], hidden.shape[-1]).sum(
            dim=1, dtype=torch.float32).to(hidden.dtype)
    return torch.zeros_like(hidden).index_add(0, token_ids, combined.to(hidden.dtype))


class LookupReduceScatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values):
        output = values.new_empty((values.size(0) // dist.get_world_size(), values.size(1)))
        dist.reduce_scatter_tensor(output, values.contiguous())
        return output

    @staticmethod
    def backward(ctx, grad):
        output = grad.new_empty((grad.size(0) * dist.get_world_size(), grad.size(1)))
        dist.all_gather_into_tensor(output, grad.contiguous())
        return output


class CpuVocabShard(nn.Module):
    def __init__(self, table, rank, world, device, training):
        super().__init__()
        rows, width = table.weight.shape
        per_rank, extra_rows = divmod(rows, world)
        self.rows = per_rank + int(rank < extra_rows)
        self.offset = rank * per_rank + min(rank, extra_rows)
        self.world = world
        self.collective_device = device
        self.weight = nn.Parameter(torch.empty(self.rows, width, dtype=torch.float32 if training else torch.bfloat16),
                                   requires_grad=training)

    def forward(self, token_ids):
        flat = token_ids.flatten().to(self.collective_device).contiguous()
        requests = flat.new_empty(flat.numel() * self.world)
        dist.all_gather_into_tensor(requests, flat)
        local = requests.cpu() - self.offset
        owns = (local >= 0) & (local < self.rows)
        embeddings = F.embedding(local.masked_fill(~owns, 0), self.weight).masked_fill(~owns[:, None], 0)
        values = embeddings.to(device=flat.device, dtype=torch.bfloat16)
        return LookupReduceScatter.apply(values).reshape(*token_ids.shape, self.weight.shape[1])


def local_view(value, rank, world):
    if not isinstance(value, DTensor):
        return value, None
    if value.placements != (Shard(0),):
        raise ValueError(f"Unexpected FSDP placements {value.placements}")
    local = value.to_local()
    offset = rank * math.ceil(value.shape[0] / world)
    return local, slice(offset, offset + local.size(0))


@torch.no_grad()
def predict(model, rows, tokenizer, device, rank, world, batch_size, binary_tokens=None):
    model.eval()
    indexed = [(index, row) for index, row in enumerate(rows) if index % world == rank]
    results = []
    global_batch = world * batch_size
    for step in range(math.ceil(len(rows) / global_batch)):
        items = indexed[step * batch_size:(step + 1) * batch_size]
        prompts = [row["prompt_ids"] for _, row in items]
        prompts += [rows[-1]["prompt_ids"]] * (batch_size - len(prompts))
        window = rows[step * global_batch:(step + 1) * global_batch]
        context = max(len(row["prompt_ids"]) for row in (*window, rows[-1])) + OPTIONS["max_tokens"]
        new_tokens = [[] for _ in prompts]
        active = [True] * batch_size
        restricted = None
        for generation_step in range(OPTIONS["max_tokens"]):
            input_ids = torch.full((batch_size, context), tokenizer.pad_token_id, device=device, dtype=torch.long)
            mask = torch.zeros_like(input_ids, dtype=torch.bool)
            positions = []
            for index, (prompt, generated) in enumerate(zip(prompts, new_tokens, strict=True)):
                sequence = prompt + generated
                length = len(sequence)
                input_ids[index, :length] = torch.tensor(sequence, device=device)
                mask[index, :length] = True
                positions.append(length - 1)
            select = (torch.arange(batch_size, device=device), torch.tensor(positions, device=device))
            logits = model(input_ids, mask, select)
            if binary_tokens is not None and generation_step == 0:
                options = logits[:, list(binary_tokens)].float()
                restricted = zip(options.argmax(-1).tolist(), (options[:, 0] - options[:, 1]).tolist(), strict=True)
            chosen = logits.argmax(-1).tolist()
            for index, token_id in enumerate(chosen):
                if token_id == tokenizer.eos_token_id:
                    active[index] = False
                elif active[index]:
                    new_tokens[index].append(token_id)
        for (index, _), generated in zip(items, new_tokens):
            text = tokenizer.decode(generated, skip_special_tokens=True)
            result = {"text": text, "parsed_answer": answer(text)}
            if restricted is not None:
                choice, margin = next(restricted)
                result["restricted"] = {"text": str(choice), "parsed_answer": choice, "margin_0_minus_1": margin}
            results.append((index, result))
        print(f"rank={rank} score_batch={step+1}", flush=True)
    return results


class Qwen4Decoder:
    def __init__(self, directory):
        config = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
        with (directory / "tiktoken.model").open("rb") as stream:
            self.token_bytes = {int(rank): base64.b64decode(token) for token, rank in map(bytes.split, stream)}
        if len(self.token_bytes) != 248044:
            raise ValueError("Unexpected Qwen4 vocabulary size")
        extra = {int(index): value for index, value in config["added_tokens_decoder"].items()}
        self.special_ids = {index for index, value in extra.items() if value["special"]}
        self.eos_token_id = next(index for index, value in extra.items() if value["content"] == config["eos_token"])
        self.pad_token_id = next(index for index, value in extra.items() if value["content"] == config["pad_token"])
        self.token_bytes.update({index: value["content"].encode("utf-8") for index, value in extra.items()})
        for index in range(248044, 248320):
            self.token_bytes.setdefault(index, f"<|reserved_token_{index}|>".encode("utf-8"))

    def decode(self, token_ids, *, skip_special_tokens):
        return b"".join(self.token_bytes[index] for index in token_ids
                        if not skip_special_tokens or index not in self.special_ids).decode("utf-8", "replace")
