"""The Identity phase's lm_head gradient: every logit's finite-difference response times the head's input, written in
bf16 into the wire that value_row_owners.reduce_early all-reduces."""
import torch


@torch.compile(dynamic=False)
def staged_product(hidden, response, out):
    out.copy_((torch.mm(hidden.to(torch.float16).T, response, out_dtype=torch.float32) * .015625).to(torch.bfloat16))
