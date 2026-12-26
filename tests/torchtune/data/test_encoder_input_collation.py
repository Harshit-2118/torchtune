# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtune.data import padded_collate, padded_collate_sft


def _collate(batch, use_sft, new_dim):
    if use_sft:
        return padded_collate_sft(batch, stack_on_new_dim=new_dim)
    return padded_collate(
        batch,
        pad_direction="right",
        keys_to_pad=["tokens", "labels"],
        padding_idx={"tokens": 0, "labels": -100},
        stack_on_new_dim=new_dim,
    )


@pytest.mark.parametrize("use_sft", [False, True])
@pytest.mark.parametrize("new_dim", [False, True])
@pytest.mark.parametrize("reverse_keys", [False, True])
def test_preserves_all_encoder_fields(use_sft, new_dim, reverse_keys):
    batch = []
    for i in range(2):
        vision = {
            "images": [torch.full((2, 3), i + 1)],
            "aspect_ratio": torch.full((1, 2), i + 3),
        }
        fields = {
            "vision": vision,
            "audio": {"features": torch.full((1, 4), i + 5)},
        }
        if reverse_keys:
            fields = dict(reversed(list(fields.items())))
            fields["vision"] = dict(reversed(list(vision.items())))
        batch.append(
            {
                "tokens": [1, 2, 3][: 3 - i],
                "labels": [4, 5, 6][: 3 - i],
                "encoder_input": fields,
            }
        )
    encoder = _collate(batch, use_sft, new_dim)["encoder_input"]
    stack = torch.stack if new_dim else torch.cat
    assert encoder.keys() == {"vision", "audio"}
    assert encoder["vision"].keys() == {"images", "aspect_ratio"}
    torch.testing.assert_close(
        encoder["vision"]["images"],
        stack([torch.full((2, 3), i + 1) for i in range(2)]),
    )
    torch.testing.assert_close(
        encoder["vision"]["aspect_ratio"],
        stack([torch.full((1, 2), i + 3) for i in range(2)]),
    )
    torch.testing.assert_close(
        encoder["audio"]["features"],
        stack([torch.full((1, 4), i + 5) for i in range(2)]),
    )


@pytest.mark.parametrize("use_sft", [False, True])
@pytest.mark.parametrize("new_dim", [False, True])
def test_empty_earlier_encoder_field_does_not_drop_later_field(use_sft, new_dim):
    batch = [
        {
            "tokens": [1],
            "labels": [2],
            "encoder_input": {"empty": [], "real": torch.ones(1, 3)},
        }
    ]
    actual = _collate(batch, use_sft, new_dim)["encoder_input"]
    assert actual.keys() == {"real"}
    assert actual["real"].shape == ((1, 1, 3) if new_dim else (1, 3))


@pytest.mark.parametrize("use_sft", [False, True])
def test_empty_encoder_dict_omitted(use_sft):
    batch = [{"tokens": [1], "labels": [2], "encoder_input": {}}]
    assert "encoder_input" not in _collate(batch, use_sft, False)


@pytest.mark.parametrize("use_sft", [False, True])
@pytest.mark.parametrize("new_dim", [False, True])
def test_single_encoder_field_unchanged(use_sft, new_dim):
    batch = [
        {"tokens": [1], "labels": [2], "encoder_input": {"real": torch.ones(1, 3)}}
    ]
    actual = _collate(batch, use_sft, new_dim)["encoder_input"]
    assert actual.keys() == {"real"}
    assert actual["real"].shape == ((1, 1, 3) if new_dim else (1, 3))


@pytest.mark.parametrize("use_sft", [False, True])
def test_unsupported_later_encoder_field_raises(use_sft):
    fields = {"image": torch.ones(1, 3), "invalid": "text"}
    batch = [{"tokens": [1], "labels": [2], "encoder_input": fields}]
    with pytest.raises(ValueError, match="Unsupported type .* for key invalid"):
        _collate(batch, use_sft, False)
