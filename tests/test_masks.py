import torch

from train.rollout import IGNORE_INDEX, build_eos_ids, build_masks, valid_mask_from

EOS, EOS2, PAD = 9, 8, 0
eos_tensor = torch.tensor([EOS, EOS2])


def make(resp_rows, prompt_mask=((0, 1, 1),), K=None):
    prompt_mask = torch.tensor(prompt_mask)
    B, P = prompt_mask.shape
    K = K or len(resp_rows) // B
    prompt = torch.full((B * K, P), 5)
    gens = torch.cat([prompt, torch.tensor(resp_rows)], dim=1)
    return build_masks(gens, prompt_mask, P, K, eos_tensor), gens, P


def test_eos_inside_keeps_eos_and_masks_after():
    m, gens, P = make([[1, 2, EOS, PAD, PAD]])
    assert m.resp_mask.tolist() == [[1, 1, 1, 0, 0]]
    assert m.labels[0, P:].tolist() == [1, 2, EOS, IGNORE_INDEX, IGNORE_INDEX]


def test_eos_at_last_position():
    m, _, _ = make([[1, 2, 3, 4, EOS]])
    assert m.resp_mask.tolist() == [[1, 1, 1, 1, 1]]
    assert m.is_eos[0].tolist() == [False] * 4 + [True]


def test_missing_eos_keeps_everything():
    m, _, _ = make([[1, 2, 3, 4, 5]])
    assert m.resp_mask.tolist() == [[1, 1, 1, 1, 1]]
    assert m.is_eos.sum().item() == 0


def test_only_first_eos_counts_and_any_eos_id():
    # EOS2 then EOS: the response ends at the first EOS-set token
    m, _, _ = make([[1, EOS2, 2, EOS, 3]])
    assert m.resp_mask.tolist() == [[1, 1, 0, 0, 0]]


def test_pads_after_eos_masked_even_if_pad_equals_eos():
    # Qwen pads with a token that may equal an EOS id: everything after the first EOS is masked
    m, _, _ = make([[1, EOS, EOS, EOS, EOS]])
    assert m.resp_mask.tolist() == [[1, 1, 0, 0, 0]]


def test_attn_action_and_grouping():
    # 2 prompts (left padded), K=2 -> rows 0,1 belong to prompt 0; rows 2,3 to prompt 1
    resp = [[1, EOS, 0], [1, 2, 3], [EOS, 0, 0], [4, 5, EOS]]
    m, gens, P = make(resp, prompt_mask=((0, 1, 1), (1, 1, 1)), K=2)
    assert m.attn_mask[:, :P].tolist() == [[0, 1, 1], [0, 1, 1], [1, 1, 1], [1, 1, 1]]
    assert (m.action_mask[:, :P] == 0).all()
    assert torch.equal(m.action_mask[:, P:], m.resp_mask)
    assert torch.equal(m.attn_mask[:, P:], m.resp_mask)
    assert (m.labels[:, :P] == IGNORE_INDEX).all()
    kept = m.action_mask == 1
    assert torch.equal(m.labels[kept], gens[kept])


def test_valid_mask_is_shifted_action_mask():
    resp = [[1, EOS, 0], [1, 2, 3]]
    m, _, P = make(resp, prompt_mask=((1, 1),), K=2)
    vm = valid_mask_from(m.action_mask, B=1, K=2)
    assert vm.shape == (1, 2, P + 3 - 1)
    assert torch.equal(vm.view(2, -1), m.action_mask[:, 1:].float())
    # position t of the shifted labels predicts token t+1: first response token sits at index P-1
    assert vm[0, 0].tolist() == [0, 1, 1, 0]


def test_build_eos_ids():
    assert build_eos_ids([151645, 151643], 151645) == [151643, 151645]
    assert build_eos_ids(151643, 151645) == [151643, 151645]
    assert build_eos_ids(None, 7) == [7]
