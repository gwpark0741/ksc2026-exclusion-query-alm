"""Model loading, input construction and Yes/No scoring.

Qwen models are scored with z = logit(Yes) - logit(No) at the first answer position.
Gemma 3n and Phi-4-multimodal use the log-sum-exp over single-token " Yes"/"Yes" and " No"/"No".
"""
import numpy as np
import soundfile as sf
import torch

from .common import LENGTH, SR


def expected_length(item):
    return LENGTH['synthetic' if item.get('group') == 'val_single' else 'real']


# ---------------------------------------------------------------- Qwen-Omni

def yes_no_tokens(tokenizer):
    tokens = [tokenizer.encode(t, add_special_tokens=False) for t in ('Yes', 'No')]
    assert all(len(t) == 1 for t in tokens)
    assert [tokenizer.decode(t) for t in tokens] == ['Yes', 'No']
    return [t[0] for t in tokens]


def load_qwen(path, family, revision=None, device_map=None, max_memory=None):
    """Thinker only (no talker), bf16, frozen. family: qwen2.5-omni | qwen3-omni."""
    import transformers as tr
    if family == 'qwen2.5-omni':
        processor = tr.Qwen2_5OmniProcessor.from_pretrained(path, revision=revision)
        cls = tr.Qwen2_5OmniThinkerForConditionalGeneration
    else:
        processor = tr.Qwen3OmniMoeProcessor.from_pretrained(path, revision=revision)
        cls = tr.Qwen3OmniMoeThinkerForConditionalGeneration
        device_map = device_map or {'': 0}
    processor.tokenizer.padding_side = 'left'
    extra = {} if device_map is None else dict(device_map=device_map)
    if max_memory:
        extra['max_memory'] = max_memory
    model, info = cls.from_pretrained(path, revision=revision, dtype=torch.bfloat16, output_loading_info=True, **extra)
    assert not info['missing_keys'] and not info.get('mismatched_keys') and not info.get('error_msgs')
    assert all(k.startswith(('talker.', 'code2wav.', 'token2wav.')) for k in info['unexpected_keys'])
    assert not hasattr(model, 'talker')
    model.requires_grad_(False).eval()
    if device_map is None:
        model.cuda()
    if family == 'qwen3-omni':
        model.config.use_cache = False
    return processor, model, yes_no_tokens(processor.tokenizer)


def encode(processor, path, text, length, device='cuda'):
    """One chat turn: audio then question; template default system prompt."""
    x, sr = sf.read(path, dtype='float32')
    assert sr == SR and x.shape == (length,) and np.isfinite(x).all(), path
    messages = [dict(role='user', content=[dict(type='audio', audio=str(path)), dict(type='text', text=text)])]
    template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[template], audio=[x], sampling_rate=SR, padding=True,
                      return_tensors='pt').to(device, dtype=torch.bfloat16)
    assert batch.attention_mask[:, -1].all(), 'Score the first answer token after the full prompt'
    return batch


@torch.inference_mode()
def dual_score(model, batch, tokens, check=False):
    """bf16 lm_head logit difference and its fp32 recomputation from the final hidden state."""
    output = model(**batch, use_cache=False, output_hidden_states=True)
    h = output.hidden_states[-1]
    head = model.get_output_embeddings()
    assert head.bias is None
    values = output.logits[:, -1, tokens].float()
    if check:
        reconstructed = head(h.to(head.weight.device))[:, -1, tokens]
        expected = output.logits[:, -1, tokens].to(reconstructed.device)
        assert reconstructed.dtype == expected.dtype == torch.bfloat16
        assert torch.equal(reconstructed, expected), 'hidden state is not the exact lm_head input'
    bf16 = values[:, 0] - values[:, 1]
    w = head.weight
    fp32 = h[:, -1].to(w.device).float() @ (w[tokens[0]] - w[tokens[1]]).float()
    assert torch.isfinite(bf16).all() and torch.isfinite(fp32).all()
    return dict(bf16_z=float(bf16[0]), fp32_z=float(fp32[0]),
                bf16_p=float(bf16.sigmoid()[0]), fp32_p=float(fp32.sigmoid()[0]))


# ---------------------------------------------------------------- Gemma 3n / Phi-4-multimodal

def load_external(name, path, revision=None):
    import transformers as tr
    processor = tr.AutoProcessor.from_pretrained(path, revision=revision, trust_remote_code=name == 'phi')
    cls = {'gemma': 'Gemma3nForConditionalGeneration', 'phi': 'AutoModelForCausalLM'}[name]
    attention = {'_attn_implementation': 'eager'} if name == 'phi' else {'attn_implementation': 'eager'}
    model = getattr(tr, cls).from_pretrained(path, revision=revision, torch_dtype=torch.bfloat16, device_map='cuda:0',
                                             **attention, trust_remote_code=name == 'phi').eval().requires_grad_(False)
    return processor, model


def candidates(tokenizer):
    encoded = {s: tokenizer.encode(s, add_special_tokens=False) for s in ('Yes', ' Yes', 'No', ' No')}
    # Only single-token vocabulary entries qualify.
    yes = sorted({encoded[s][0] for s in ('Yes', ' Yes') if len(encoded[s]) == 1})
    no = sorted({encoded[s][0] for s in ('No', ' No') if len(encoded[s]) == 1})
    assert yes and no and not set(yes) & set(no), encoded
    return yes, no


def score_external(logits, yes, no):
    logp = logits.float().log_softmax(-1)
    z = torch.logsumexp(logp[yes], 0) - torch.logsumexp(logp[no], 0)
    assert torch.isfinite(z)
    return dict(z=z.item(), p=z.sigmoid().item())


def batch_external(name, processor, path, text, length, dtype):
    x, sr = sf.read(path, dtype='float32')
    assert sr == SR and x.ndim == 1 and np.isfinite(x).all() and len(x) == length, path
    if name == 'phi':
        message = [dict(role='user', content='<|audio_1|>' + text)]
        prompt = processor.tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        batch = processor(text=prompt, audios=[(x, sr)], return_tensors='pt')
    else:
        message = [dict(role='user', content=[dict(type='audio', path=str(path)), dict(type='text', text=text)])]
        batch = processor.apply_chat_template(message, tokenize=True, add_generation_prompt=True,
                                              return_dict=True, return_tensors='pt')
    assert batch['attention_mask'][0, -1] == 1
    return batch.to('cuda:0', dtype=dtype)


def external_logits(name, model, batch):
    # Phi remote code does not accept logits_to_keep; Gemma needs the cache for its shared KV layers.
    kwargs = {} if name == 'phi' else dict(logits_to_keep=1)
    return model(**batch, use_cache=name == 'gemma', **kwargs).logits[0, -1]
