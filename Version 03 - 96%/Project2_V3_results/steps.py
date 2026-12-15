"""Formatting for training on complete, unchanged expressions. This module is absent at inference."""
import re
import torch
from transformers import GenerationConfig
from predict import messages

def digits(r):
    m = re.fullmatch(r"([0-9]{2}) \* ([0-9])([0-9]) - ([0-9]{2})", r["expression"])
    return m.groups() if m else None


def fragment(row, proposed):
    # This is a response scaffold for a training question. Copy one digit into the tens place.
    # The LLM generates all numerical results. The scaffold contains no answers.
    a, tens, units, last = digits(row)
    if not proposed:
        return a+" * "+tens+"0 = "
    if len(proposed)==1:
        return "\n"+a+" * "+units+" = "
    if len(proposed)==2:
        return "\nSum: "+proposed[0]+" + "+proposed[1]+" = "
    return "\nSubtract: "+proposed[2]+" - "+last+" = "


def parts(row, nums):
    """Supervise the copied input symbols, format and original answer. Mask all intermediate numbers."""
    a, tens, units, last = digits(row)
    if nums is None:
        return [(fragment(row, []), True)], False
    if not isinstance(nums,list) or len(nums)!=4 or nums[-1]!=row["answer"] or any(
            re.fullmatch(r"[0-9]{1,4}",x) is None for x in nums):
        raise ValueError("Unverified training continuation")
    t, u, both, _ = nums
    gold = row["answer"]
    return [(fragment(row,[]),True), (t,False),
            (fragment(row,[t]),True), (u,False),
            ("\nSum: ",True),(t,False),(" + ",True),(u,False),(" = ",True),(both,False),
            ("\nSubtract: ",True),(both,False),(" - "+last+" = "+gold+"\nFINAL: "+gold,True)], True


@torch.inference_mode()
def collect(net, tok, batch, sample=False):
    # Keep the original user message for every stage of the SAME training response.
    # No standalone subquestions are created, labeled or added to the dataset.
    net.eval()
    config = dict(do_sample=sample, num_beams=1, num_return_sequences=1, max_new_tokens=5,
                  eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, use_cache=True,
                  repetition_penalty=1.0)
    if sample:
        config.update(temperature=.7,top_p=.95,top_k=0)
    cfg = GenerationConfig(**config)
    context=[tok.apply_chat_template(messages(r["expression"]),tokenize=False,
             add_generation_prompt=True) for r in batch]
    nums=[[] for r in batch]
    active=list(range(len(batch)))
    for step in range(4):
        if not active:
            break
        for i in active:
            context[i]+=fragment(batch[i], nums[i])
        pack=tok([context[i] for i in active],padding=True,return_tensors="pt",
                 add_special_tokens=False).to(net.device)
        tokens=net.generate(**pack,generation_config=cfg)[:,pack.input_ids.size(1):]
        texts=tok.batch_decode(tokens,skip_special_tokens=True)
        keep=[]
        for i,text in zip(active,texts):
            m=re.match(r"([0-9]{1,4})(?![0-9])",text)
            if not m:
                continue
            nums[i].append(m[1])
            context[i]+=m[1]
            keep.append(i)
        active=keep
    return {r["id"]:v for r,v in zip(batch,nums) if len(v)==4 and v[-1]==r["answer"]}
