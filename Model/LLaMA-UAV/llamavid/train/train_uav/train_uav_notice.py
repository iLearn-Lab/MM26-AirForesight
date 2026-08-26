# Attention mechanism will be selected based on use_custom_causal_mask parameter
# from llamavid.train.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
# from llamavid.train.llama_attn_monkey_patch import replace_llama_attn_with_common_attn
# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
# ------------------------------------------------------------------------
# Modified from LLaVA (https://github.com/haotian-liu/LLaVA)
# ------------------------------------------------------------------------
import os
import copy
import random
from dataclasses import dataclass, field
import json
import logging
import pathlib
from typing import Dict, Optional, Sequence, List
import pickle
import math
import time

import torch
import torch.nn.functional as F

import transformers

from llamavid.constants import *
from torch.utils.data import Dataset
from llamavid.train.llava_trainer import LLaVATrainer

from llamavid import conversation as conversation_lib
from llamavid.model import *
from llava.mm_utils import tokenizer_image_token

from PIL import Image
import numpy as np
from decord import VideoReader, cpu


local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)

def rotation_matrix_from_vector(x, y):
    v_x = np.array([x, y, 0])
    v_x = v_x / np.linalg.norm(v_x)
    v_y = np.array([-v_x[1], v_x[0], 0])
    v_y = v_y / np.linalg.norm(v_y)
    v_z = np.array([0, 0, 1])
    rotation_matrix = np.column_stack((v_x, v_y, v_z))
    return rotation_matrix

def transform_point(point, rotation_matrix):
    return np.dot(point, rotation_matrix)

def waypoint2angle(waypoints):
    angle_and_norm = []
    for waypoint in waypoints:
        norm = np.linalg.norm(waypoint)
        angle = waypoint / (norm + 1e-6)
        angle_and_norm.append([angle[0], angle[1], angle[2], norm])
    return np.array(angle_and_norm)

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    version: Optional[str] = field(default="v0")
    freeze_backbone: bool = field(default=False)
    tune_mm_mlp_adapter: bool = field(default=False)
    tune_waypoint_predictor: bool = field(default=True)
    vision_tower: Optional[str] = field(default=None)
    image_processor: Optional[str] = field(default=None)
    mm_vision_select_layer: Optional[int] = field(default=-1)   # default to the last layer
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default='linear')
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_vision_select_feature: Optional[str] = field(default="patch")
    bert_type: Optional[str] = field(default="qformer_pretrain")
    num_query: Optional[int] = field(default=32)
    pretrain_qformer: Optional[str] = field(default=None)
    compress_type: Optional[str] = field(default=None)
    
    use_angle_and_norm_loss: bool = field(default=True)
    use_history_images: bool = field(default=False)
    history_token_num: int = field(default=16, metadata={"help": "Number of history frames to use when loading images"})
    pred_waypoint: bool = field(default=True, metadata={"help": "Whether to predict waypoint"})
    pred_map_mask: bool = field(default=False, metadata={"help": "Whether to predict semantic map mask (21 classes)"})
    semantic_map_size: int = field(default=224, metadata={"help": "Size of semantic map (square, H=W)"})
    num_semantic_map_token: int = field(default=9, metadata={"help": "Number of semantic map tokens to use"})
    patch_size: int = field(default=16, metadata={"help": "Patch size for semantic map decoder"})
    freeze_semantic_map_position_embedding: bool = field(default=False, metadata={"help": "Whether to freeze semantic map position embedding"})
    semantic_map_mask_loss_scale: float = field(default=1.0, metadata={"help": "Loss scale for semantic map mask prediction"})
    num_semantic_map_mask_classes: int = field(default=20, metadata={"help": "Number of classes for semantic map mask (0=background, 1-19=semantic classes)"})
    semantic_map_mask_decoder_depth: int = field(default=2, metadata={"help": "Depth (number of blocks) for semantic map mask decoder"})
    semantic_map_mask_class_weights: List[float] = field(default_factory=lambda: [0.5] + [1.0]*19, metadata={"help": "Class weights for weighted cross-entropy loss in mask prediction. Default: [0.1] + [1.5]*19 (20 classes: background=0.1, semantic classes=1.5)"})
    random_zero_map_mask_token_embed: bool = field(default=False, metadata={"help": "Whether to randomly zero out map mask token embeddings during training with 0.3 probability"})
    random_zero_map_mask_token_embed_prob: float = field(default=0.3, metadata={"help": "Probability of enabling random map mask token embedding zeroing (default: 0.3)"})
    
    pretrain_checkpoint_path: Optional[str] = field(default=None, metadata={"help": "Path to pretrained checkpoint directory"})
    use_custom_causal_mask: bool = field(default=True, metadata={"help": "Whether to use custom causal mask (common attn) or flash attention. If True, use common attn; if False, use flash attn"})
    # Future map mask prediction 
    pred_future_map_mask: bool = field(default=False, metadata={"help": "Whether to predict future semantic map mask (10 steps ahead)"})
    future_map_steps_ahead: int = field(default=10, metadata={"help": "How many steps ahead to predict the future map (default: 10)"})
    # Next waypoint mask prediction
    pred_next_waypoint_mask: bool = field(default=False, metadata={"help": "Whether to predict next waypoint trajectory mask (binary: 0=background, 1=trajectory)"})
    next_waypoint_mask_loss_scale: float = field(default=1.0, metadata={"help": "Loss scale for next waypoint mask prediction"})
    next_waypoint_mask_class_weights: List[float] = field(default_factory=lambda: [0.1, 1.0], metadata={"help": "Class weights for next waypoint mask (2 classes: background=0.1, trajectory=1.5)"})
    
    use_trajectory_direction_constraint: bool = field(default=False, metadata={"help": "Whether to use trajectory direction constraint loss"})
    trajectory_direction_constraint_loss_scale: float = field(default=1.0, metadata={"help": "Loss scale for trajectory direction constraint"})
    # Prompt before special tokens to guide model imagination
    use_mask_prompt: bool = field(default=False, metadata={"help": "Whether to add prompt before map_mask and future_map_mask tokens to guide model imagination"})
    map_mask_prompt_text: str = field(default="First, imagine the current semantic overhead map:", metadata={"help": "Prompt text to add before map_mask tokens"})
    future_map_mask_prompt_text: str = field(default="Finally, imagine the future semantic map after executing actions:", metadata={"help": "Prompt text to add before future_map_mask tokens"})
    use_aligned_topdown_map: bool = field(default=False, metadata={"help": "Whether to use aligned topdown map for map generation"})
    unfreeze_qformer: bool = field(default=False, metadata={"help": "Whether to unfreeze qformer weights"})

@dataclass
class DataArguments:
    data_path: str = field(default=None,
                           metadata={"help": "Path to the training data json."})
    dataset_path: str = field(default=None,
                           metadata={"help": "Path to the raw data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_folder: Optional[str] = field(default=None)
    video_folder: Optional[str] = field(default=None)
    video_fps: Optional[int] = field(default=1)
    video_token: Optional[int] = field(default=2)
    image_aspect_ratio: str = 'square'
    image_grid_pinpoints: Optional[str] = field(default=None)
    input_prompt: Optional[str] = field(default=None)
    refine_prompt: Optional[bool] = field(default=True)

    dataset_type: Optional[str] = field(default="original")
    skip_map_names: Optional[List[str]] = field(default=None,
                                                 metadata={"help": "List of map names to skip during dataset loading."})

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    freeze_mm_mlp_adapter: bool = field(default=False)
    mpt_attn_impl: Optional[str] = field(default="triton")
    model_max_length: int = field(
        default=512,
        metadata={
            "help":
            "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    group_by_modality_length: bool = field(default=False)
    lr_multi: Optional[str] = field(default=None)
    lr_multi_mode: Optional[str] = field(
        default="ratio",
        metadata={
            "help": (
                "How to interpret lr_multi values: "
                "'fixed' (always absolute lr), "
                "'ratio' (always base_lr * value)."
            )
        },
    )
    adam_beta1: float = field(default=0.9, metadata={"help": "Beta1 for AdamW optimizer (momentum decay rate)"})
    adam_beta2: float = field(default=0.999, metadata={"help": "Beta2 for AdamW optimizer (variance decay rate)"})
    adam_epsilon: float = field(default=1e-8, metadata={"help": "Epsilon for AdamW optimizer (numerical stability)"})


def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                logging.warning(f"{name}: param.ds_status != ZeroParamStatus.NOT_AVAILABLE: {param.ds_status}")
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


# Borrowed from peft.utils.get_peft_model_state_dict
def get_peft_state_maybe_zero_3(named_params, bias):
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias:
            if bias_name in lora_bias_names:
                to_return[bias_name] = t
    else:
        raise NotImplementedError
    to_return = {k: maybe_zero_3(v, ignore_status=True) for k, v in to_return.items()}
    return to_return


def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True):
    to_return = {k: t for k, t in named_params if "lora_" not in k}
    if require_grad_only:
        to_return = {k: t for k, t in to_return.items() if t.requires_grad}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def find_all_linear_names(model):
    cls = torch.nn.Linear
    lora_module_names = set()
    # 跳过这些层，只在LLM中加lora参数
    # multimodal_keywords = ['mm_projector', 'vision_tower', 'vision_resampler', 'vlm_att']
    multimodal_keywords = ['mm_projector', 'vision_tower', 'vision_resampler', 'vlm_att', 'waypoint', 'history_predictor', 'history_preprocessor', 'is_help_predictor', 'semantic', 'frontcamera', 'history','map','future'] # end_predictor
    
    for name, module in model.named_modules():
        if any(mm_keyword in name for mm_keyword in multimodal_keywords):
            continue
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if 'lm_head' in lora_module_names: # needed for 16-bit
        lora_module_names.remove('lm_head')
    return list(lora_module_names)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer,
                                   output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        rank0_print(f"[Save] DeepSpeed checkpoint -> {output_dir}")
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {
            key: value.cpu()
            for key, value in state_dict.items()
        }
        del state_dict
        total_params = sum([t.numel() for t in cpu_state_dict.values()]) / 1e9
        rank0_print(f"[Save] Full model ({len(cpu_state_dict)} keys, {total_params:.2f}B params) -> {output_dir}")
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    """Resize tokenizer and embedding.

    Note: This is the unoptimized version that may make your embedding size not be divisible by 64.
    """
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg
        
def smarter_tokenizer_and_embedding_resize(
    special_tokens_list: List,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    """Resize tokenizer and embedding.

    Note: This is the unoptimized version that may make your embedding size not be divisible by 64.
    """
    num_new_tokens = tokenizer.add_tokens(special_tokens_list, special_tokens=True)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg


def _tokenize_fn(strings: Sequence[str],
                 tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ) for text in strings
    ]
    input_ids = labels = [
        tokenized.input_ids[0] for tokenized in tokenized_list
    ]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item()
        for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )


def _mask_targets(target, tokenized_lens, speakers):
    # cur_idx = 0
    cur_idx = tokenized_lens[0]
    tokenized_lens = tokenized_lens[1:]
    target[:cur_idx] = IGNORE_INDEX
    for tokenized_len, speaker in zip(tokenized_lens, speakers):
        if speaker == "human":
            target[cur_idx+2:cur_idx + tokenized_len] = IGNORE_INDEX
        cur_idx += tokenized_len


def _add_speaker_and_signal(header, source, get_conversation=True):
    """Add speaker and start/end signal on each round."""
    BEGIN_SIGNAL = "### "
    END_SIGNAL = "\n"
    conversation = header
    for sentence in source:
        from_str = sentence["from"]
        if from_str.lower() == "human":
            from_str = conversation_lib.default_conversation.roles[0]
        elif from_str.lower() == "gpt":
            from_str = conversation_lib.default_conversation.roles[1]
        else:
            from_str = 'unknown'
        sentence["value"] = (BEGIN_SIGNAL + from_str + ": " +
                             sentence["value"] + END_SIGNAL)
        if get_conversation:
            conversation += sentence["value"]
    conversation += BEGIN_SIGNAL
    return conversation


def preprocess_multimodal(
    sources: Sequence[str],
    data_args: DataArguments,
    stage = None,
    delta = None,
    cur = None,
    use_history_images = False
) -> Dict:
    """
        process image token's representation
    """
    is_multimodal = data_args.is_multimodal
    if not is_multimodal:
        return sources

    for source in sources:
        for sentence in source:
            if DEFAULT_IMAGE_TOKEN in sentence['value']:
                sentence['value'] = sentence['value'].replace(DEFAULT_IMAGE_TOKEN, '').strip()
                sentence['prompt'] = copy.deepcopy(sentence['value'])
                
                # Insert history image token if using history images
                history_part = ''
                if use_history_images:
                    history_part = 'History image: ' + DEFAULT_HISTORY_IMAGE_TOKEN + '\n\n'
                # import ipdb;ipdb.set_trace()
                sentence['value'] = (
                    '\n\nStage:' 
                    + stage 
                    + '\n\nPrevious displacement:' 
                    + delta  
                    + '\n\nCurrent position:' 
                    + cur + '\n\n' 
                    + history_part 
                    + 'Current image:' 
                    + DEFAULT_IMAGE_TOKEN 
                    + '\n\nInstruction:' 
                    + sentence['value']
                )
                sentence['value'] = sentence['value'].strip()
                if "mmtag" in conversation_lib.default_conversation.version:
                    sentence['value'] = sentence['value'].replace(DEFAULT_IMAGE_TOKEN, '<Image>' + DEFAULT_IMAGE_TOKEN + '</Image>')
            replace_token = DEFAULT_IMAGE_TOKEN
            if data_args.mm_use_im_start_end:
                replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
            sentence["value"] = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, replace_token)

    return sources


def preprocess_multimodal_movie(
    sources: Sequence[str],
    data_args: DataArguments,
    video_inputs: str
) -> Dict:
    is_multimodal = data_args.is_multimodal
    if not is_multimodal:
        return sources

    for source in sources:
        for sentence in source:
            if DEFAULT_IMAGE_TOKEN in sentence['value']:
                prompt = sentence['value'].replace(DEFAULT_IMAGE_TOKEN, '').strip()
            replace_token = video_inputs
            if data_args.mm_use_im_start_end:
                replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
            sentence["value"] = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, replace_token)

    return sources, prompt


def preprocess_imgsp_v1(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False,
    img_token: str = '<image>',
    refine_prompt: bool = False,
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    guided_prompt = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        img_in_text = False
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            
            # add guided prompt
            if role==conv.roles[0]:
                guided_sent = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, '').replace('\n', '')
                if refine_prompt:
                    # only keep the useful part of the prompt
                    if '\n' in guided_sent:
                        for _sent in guided_sent.split('\n'):
                            if '?' in _sent:
                                guided_sent = _sent
                                break
                guided_prompt.append(guided_sent)
            # check if image token in text
            if img_token in sentence["value"]:
                img_in_text = True
            # add image token to all sentence if multimoal input
            if role==conv.roles[0] and img_in_text and img_token not in sentence["value"]:
                # randomly add image token to the beginning or end of the sentence
                if random.randint(0,1)==0:
                    img_conv = img_token + '\n' + sentence["value"]
                else:
                    img_conv = sentence["value"] + '\n' + img_token
                
                conv.append_message(role, img_conv)
            else:
                conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())
    # import ipdb;ipdb.set_trace()
    # Tokenize conversations
    if has_image:
        input_ids = torch.stack([tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.TWO

    # Mask targets
    sep = conv.sep + conv.roles[1] + ": "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
        prompt=guided_prompt,
    )


def preprocess_imgsp_uav(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False,
    img_token: str = '<image>',
    refine_prompt: bool = False,
    pred_waypoint: bool = True,
    pred_map_mask: bool = False,
    pred_future_map_mask: bool = False,
    num_semantic_map_token: int = 9,
    use_mask_prompt: bool = False,
    map_mask_prompt_text: str = "First, imagine the current semantic overhead map:",
    future_map_mask_prompt_text: str = "Finally, imagine the future semantic map after executing actions:",
) -> Dict:

    conv = conversation_lib.conv_vicuna_imgsp_uav.copy()

    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    guided_prompt = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        img_in_text = False
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            
            # add guided prompt
            if role==conv.roles[0]:
                guided_sent = sentence["prompt"].replace(DEFAULT_IMAGE_TOKEN, '').replace('\n', '')
                if refine_prompt:
                    # only keep the useful part of the prompt
                    object_description = guided_sent.split('degrees from you.')[-1].replace('Please control the drone and find the target.', '').strip()
                    guided_sent = 'Please pay attention to the obstacles in images and approach the object described below: ' + object_description

                guided_prompt.append(guided_sent)
            # check if image token in text
            if img_token in sentence["value"]:
                img_in_text = True
            # add image token to all sentence if multimoal input
            if role==conv.roles[0] and img_in_text and img_token not in sentence["value"]:
                # randomly add image token to the beginning or end of the sentence
                img_conv = img_token + '\n' + sentence["value"]
                
                conv.append_message(role, img_conv)
            else:
                conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())
    # import ipdb;ipdb.set_trace()
    # Tokenize conversations
    if has_image:
        input_ids = torch.stack([tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    # import ipdb;ipdb.set_trace()
    map_mask_prompt_tokens = None
    future_map_mask_prompt_tokens = None
    if use_mask_prompt:
        if pred_map_mask:
            encoded = tokenizer(map_mask_prompt_text, return_tensors="pt", add_special_tokens=False).input_ids
            map_mask_prompt_tokens = encoded[0]  # [num_prompt_tokens]
        if pred_future_map_mask:
            encoded = tokenizer(future_map_mask_prompt_text, return_tensors="pt", add_special_tokens=False).input_ids
            future_map_mask_prompt_tokens = encoded[0]  # [num_prompt_tokens]

    # 计算需要插入的token数量
    num_extra_tokens = 0
    if pred_waypoint:
        num_extra_tokens += 1  # waypoint token
    if pred_map_mask:
        num_extra_tokens += num_semantic_map_token
        if use_mask_prompt and map_mask_prompt_tokens is not None:
            num_extra_tokens += len(map_mask_prompt_tokens)
    if pred_future_map_mask:
        num_extra_tokens += num_semantic_map_token
        if use_mask_prompt and future_map_mask_prompt_tokens is not None:
            num_extra_tokens += len(future_map_mask_prompt_tokens)
    
    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.TWO

    # Mask targets
    sep = conv.sep + conv.roles[1] + ": "
    assistant_after_positions = []  # ASSISTANT:之后的位置
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        assistant_after_pos = None
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            # if len(parts) != 2:
            #     break
            
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            # import ipdb;ipdb.set_trace()
            instruction_text = parts[0]
            # 标记 stage 指令对应的 token，供 student waypoint 在 attention 中屏蔽
            if i == 0 and "Stage:" in instruction_text and "Previous" in instruction_text:
                stage_start = instruction_text.find(" Stage:")
                previous_start = instruction_text.find("Previous displacement:") 
                
                if previous_start > stage_start:
                    try:
                        # 编码前后文
                        prefix_text = instruction_text[:stage_start]
                        prefix_token_len = len(tokenizer(prefix_text, add_special_tokens=False)['input_ids'])
                        
                        up_to_previous_text = instruction_text[:previous_start]
                        up_to_previous_token_len = len(tokenizer(up_to_previous_text, add_special_tokens=False)['input_ids'])
                        
                        # 计算Stage部分的token范围
                        stage_token_start = prefix_token_len
                        stage_token_end = up_to_previous_token_len
                        
                        start_idx = cur_len + stage_token_start
                        end_idx = min(cur_len + stage_token_end, cur_len + instruction_len, len(target))
                        
                        if start_idx < end_idx:  # 确保有有效的范围
                            target[start_idx:end_idx] = STAGE_LABEL_TOKEN
                                
                    except Exception as e:
                        # print(f"Error in stage labeling: {e}")
                        pass
            
            # 记录ASSISTANT:之后的位置（instruction_len之后，即answer开始的位置）
            if assistant_after_pos is None:
                assistant_after_pos = cur_len + instruction_len

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX
        assistant_after_positions.append(assistant_after_pos if assistant_after_pos is not None else cur_len)

        # if cur_len < tokenizer.model_max_length:
        #     if cur_len != total_len:
        #         target[:] = IGNORE_INDEX
    
    # import ipdb;ipdb.set_trace()
    # 修改插入位置：插入到ASSISTANT:之后
    batch_size = input_ids.shape[0]
    insert_pos_tensor = torch.tensor(assistant_after_positions, device=input_ids.device, dtype=torch.long)
    
    # 构建特殊tokens序列
    special_tokens_list = []
    if pred_map_mask:
        # add prompt tokens
        if use_mask_prompt and map_mask_prompt_tokens is not None:
            prompt_tokens_expanded = map_mask_prompt_tokens.unsqueeze(0).expand(batch_size, -1).to(input_ids.device)
            special_tokens_list.append(prompt_tokens_expanded)
        # add special token
        special_tokens_list.append(torch.full((batch_size, num_semantic_map_token), SEMANTIC_MAP_MASK_INPUT_TOKEN, dtype=torch.long, device=input_ids.device))
    if pred_future_map_mask:
        # add prompt tokens
        if use_mask_prompt and future_map_mask_prompt_tokens is not None:
            prompt_tokens_expanded = future_map_mask_prompt_tokens.unsqueeze(0).expand(batch_size, -1).to(input_ids.device)
            special_tokens_list.append(prompt_tokens_expanded)
        # add special token
        special_tokens_list.append(torch.full((batch_size, num_semantic_map_token), FUTURE_MAP_MASK_INPUT_TOKEN, dtype=torch.long, device=input_ids.device))
    if pred_waypoint:
        special_tokens_list.append(torch.full((batch_size, 1), WAYPOINT_INPUT_TOKEN, dtype=torch.long, device=input_ids.device))
    
    if len(special_tokens_list) > 0:
        special_tokens = torch.cat(special_tokens_list, dim=1)
    else:
        special_tokens = torch.empty((batch_size, 0), dtype=torch.long, device=input_ids.device)
    
    input_ids_pad = torch.stack([
        torch.cat([
            input_ids[i, :insert_pos_tensor[i]],
            special_tokens[i],
            input_ids[i, insert_pos_tensor[i]:]
        ], dim=0)
        for i in range(batch_size)
    ], dim=0)
    
    # special tokens use special label tokens
    label_tokens_list = []
    if pred_map_mask:
        # The prompt label is set to IGNORE_INDEX
        if use_mask_prompt and map_mask_prompt_tokens is not None:
            label_tokens_list.append(torch.full((batch_size, len(map_mask_prompt_tokens)), IGNORE_INDEX, dtype=torch.long, device=targets.device))
        label_tokens_list.append(torch.full((batch_size, num_semantic_map_token), SEMANTIC_MAP_MASK_LABEL_TOKEN, dtype=torch.long, device=targets.device))
    if pred_future_map_mask:
        # The prompt label is set to IGNORE_INDEX
        if use_mask_prompt and future_map_mask_prompt_tokens is not None:
            label_tokens_list.append(torch.full((batch_size, len(future_map_mask_prompt_tokens)), IGNORE_INDEX, dtype=torch.long, device=targets.device))
        label_tokens_list.append(torch.full((batch_size, num_semantic_map_token), FUTURE_MAP_MASK_LABEL_TOKEN, dtype=torch.long, device=targets.device))
    if pred_waypoint:
        label_tokens_list.append(torch.full((batch_size, 1), WAYPOINT_LABEL_TOKEN, dtype=torch.long, device=targets.device))
    # import ipdb;ipdb.set_trace()
    if len(label_tokens_list) > 0:
        label_tokens = torch.cat(label_tokens_list, dim=1)
    else:
        label_tokens = torch.empty((batch_size, 0), dtype=torch.long, device=targets.device)
    
    targets_pad = torch.stack([
        torch.cat([
            targets[i, :insert_pos_tensor[i]],
            label_tokens[i],  
            targets[i, insert_pos_tensor[i]:]  
        ], dim=0)
        for i in range(batch_size)
    ], dim=0)
    
    return dict(
        input_ids=input_ids_pad,
        labels=targets_pad,
        prompt=guided_prompt,
    )
 

def preprocess(
    sources: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False,
    prompt: str = None,
    refine_prompt: bool = False,
    pred_waypoint: bool = True,
    pred_map_mask: bool = False,
    pred_future_map_mask: bool = False,
    num_semantic_map_token: int = 9,
    use_mask_prompt: bool = False,
    map_mask_prompt_text: str = "First, imagine the current semantic overhead map:",
    future_map_mask_prompt_text: str = "Finally, imagine the future semantic map after executing actions:",
) -> Dict:
    """
    Given a list of sources, each is a conversation list. This transform:
    1. Add signal '### ' at the beginning each sentence, with end signal '\n';
    2. Concatenate conversations together;
    3. Tokenize the concatenated conversation;
    4. Make a deepcopy as the target. Mask human words with IGNORE_INDEX.
    """
    if conversation_lib.default_conversation.version.startswith("imgsp_uav"):
        return preprocess_imgsp_uav(sources, tokenizer, has_image=has_image, refine_prompt=refine_prompt, 
                                   pred_waypoint=pred_waypoint,
                                   pred_map_mask=pred_map_mask,
                                   pred_future_map_mask=pred_future_map_mask,
                                   num_semantic_map_token=num_semantic_map_token,
                                   use_mask_prompt=use_mask_prompt,
                                   map_mask_prompt_text=map_mask_prompt_text,
                                   future_map_mask_prompt_text=future_map_mask_prompt_text)
    elif conversation_lib.default_conversation.version.startswith("imgsp"):
        return preprocess_imgsp_v1(sources, tokenizer, has_image=has_image, refine_prompt=refine_prompt)
    # add end signal and concatenate together
    conversations = []
    for source in sources:
        header = f"{conversation_lib.default_conversation.system}\n\n"
        conversation = _add_speaker_and_signal(header, source)
        conversations.append(conversation)
    # tokenize conversations
    def get_tokenize_len(prompts):
        return [len(tokenizer_image_token(prompt, tokenizer)) for prompt in prompts]

    if has_image:
        input_ids = [tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations]
    else:
        conversations_tokenized = _tokenize_fn(conversations, tokenizer)
        input_ids = conversations_tokenized["input_ids"]

    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        if has_image:
            tokenized_lens = get_tokenize_len([header] + [s["value"] for s in source])
        else:
            tokenized_lens = _tokenize_fn([header] + [s["value"] for s in source], tokenizer)["input_ids_lens"]
        speakers = [sentence["from"] for sentence in source]
        _mask_targets(target, tokenized_lens, speakers)

    return dict(input_ids=input_ids, labels=targets)


class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""
    RGB_FOLDER = ['frontcamera', 'leftcamera', 'rightcamera', 'rearcamera', 'downcamera']
    
    def __init__(self, data_path: str,
                 tokenizer: transformers.PreTrainedTokenizer,
                 data_args: DataArguments,
                 model_args: ModelArguments = None,
                 shuffle: bool = True):
        super(LazySupervisedDataset, self).__init__()
        list_data_dict = json.load(open(data_path, "r"))

        if data_args.skip_map_names is not None and len(data_args.skip_map_names) > 0:
            skip_map_names_set = set(data_args.skip_map_names)
            list_data_dict = [
                item for item in list_data_dict
                if item.get("json", "").split("/")[0] not in skip_map_names_set
            ]

        # import ipdb;ipdb.set_trace()
        self.dataset_path = data_args.dataset_path
        rank0_print("Formatting inputs...Skip in lazy mode")
        self.tokenizer = tokenizer
        self.list_data_dict = list_data_dict
        if shuffle:
            random.shuffle(self.list_data_dict)
        self.data_args = data_args
        self.model_args = model_args

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if 'image' in sample else 0
            length_list.append(sum(len(conv['value'].split()) for conv in sample['conversations']) + img_tokens)
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(len(conv['value'].split()) for conv in sample['conversations'])
            cur_len = cur_len if ('image' in sample) or ('video' in sample) else -cur_len
            length_list.append(cur_len)
        return length_list
    
    def find_cruise_height_idx(self, trajectory):
        z_values = np.asarray(trajectory)[:, 2]
        z_diffs = np.diff(z_values)
        threshold = 0.1
        small_diff_indices = np.where(np.abs(z_diffs) < threshold)[0]
        if len(small_diff_indices) == 0:
            
            cruise_height_idx = 0
            land_idx = len(z_diffs)
        else:
            cruise_height_idx = small_diff_indices[0]
            land_idx = small_diff_indices[-1] + 1
            if land_idx == len(z_diffs):
                land_idx = small_diff_indices[-2] + 1
        return cruise_height_idx, land_idx
    
    def get_stage(self, trajectory, frame_num):
        def turning_stage(p0,p1,p2):
            prev_vec = p1 - p0
            now_vec = p2 - p1
            delta_angle = np.arccos(np.dot(prev_vec, now_vec) / (np.linalg.norm(prev_vec)+ 1e-6) / (np.linalg.norm(now_vec)+ 1e-6)) * 180 / np.pi
            if delta_angle > 25 and delta_angle < 120:
                if int(np.cross(prev_vec, now_vec)) > 0:
                    return 'right'
                else:
                    return 'left'
            return 'cruise'
        assist = 0
        trajectory = np.asarray(trajectory)
        z_values = trajectory[:, 2]
        now_z = z_values[frame_num - 1]
        future_z = z_values[min(frame_num+2, len(z_values)-1)]
        stage = 'cruise'
        if now_z - future_z > 5:
            stage = 'take off'
        elif now_z - future_z < -5:
            stage = 'landing'
        prev_vec = np.array([0,0,0])
        if frame_num >= 2 and frame_num < len(trajectory):
            prev_vec =  np.array(trajectory[frame_num - 1, :3] - trajectory[frame_num - 2, :3])
            if stage == 'cruise':
                stage = turning_stage(trajectory[frame_num - 2 ,:2], trajectory[frame_num - 1, :2], trajectory[frame_num, :2])
        if frame_num >= 1 and frame_num < len(trajectory) - 1:
            future_p = trajectory[frame_num + 1, :2]
            next_p = trajectory[frame_num, :2]
            next_stage = turning_stage(trajectory[frame_num-1, :2], next_p, future_p)
            future_z = z_values[min(frame_num+3, len(z_values)-1)]
            if trajectory[frame_num, 2] - future_z < -5:
                next_stage = 'landing'
            if next_stage == 'left' or next_stage == 'right' or next_stage == 'landing':
                assist = 1
        return stage, prev_vec, assist
        
    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        attempt, max_attempt = 0, 15
        ori_sources = None
        suffix = None
        while attempt < max_attempt:
            infos = self.list_data_dict[i]
            json_path_rel = infos['json']
            
            traj_dir = os.path.join(self.dataset_path, *json_path_rel.split('/')[:-1])
            json_path = os.path.join(self.dataset_path, json_path_rel)
            
            frame_num = infos['frame']
            break
            
        with open(json_path, 'r') as f:
            sources = json.load(f)

        if isinstance(i, int):
            sources = [sources]
        ori_sources = copy.deepcopy(sources)
            
        assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME
        
        stage = ''
        
        if 'image_feature_path' in sources[0]:
            if self.data_args.dataset_type == "collect":   
                traj_dir = traj_dir.replace('train_dataset', 'train_dataset_collect_waypoint')
            images_npy_path = os.path.join(traj_dir, 'rgb_imgs.tensor')
            
            # Load images conditionally based on use_history_images flag
            if self.model_args.use_history_images:
                # Load frames with step size of 10, at most 5 frames
                # Every 5 consecutive images represent one frame: front, left, right, rear, down
                full_images = torch.load(images_npy_path)
                # import ipdb;ipdb.set_trace()
                # Extract frames: every 10 steps, at most 5 frames
                images = []
                step_size = 10
                max_frames = 5
                # import ipdb;ipdb.set_trace()
                # Start from frame_num-1 and go backwards with step_size
                for count in range(1, max_frames+1):
                    frame_idx = frame_num - 1 - count * step_size
                    if frame_idx < 0:
                        break
                    idx = frame_idx * 5
                    images.append(full_images[idx:idx+1])
                
                # Reverse to maintain chronological order (oldest to newest)
                images = images[::-1]
                
                # Pad history images to exactly 5 frames
                current_frame = full_images[(frame_num-1)*5:frame_num*5]
                if len(images) < max_frames:
                    pad_image = images[0] if len(images) > 0 else current_frame[0:1]
                    padding_needed = max_frames - len(images)
                    images = [pad_image] * padding_needed + images
                
                images.append(current_frame)

                image = torch.cat(images, dim=0)

            else:
                # Load only current frame
                image = torch.load(images_npy_path)[(frame_num-1)*5:frame_num*5]
            
            stage, future_delta, assist = self.get_stage(sources[0]['trajectory'], frame_num)

            cur_pos = sources[0]['trajectory'][frame_num - 1][:3]
            x, y = ori_sources[0]['trajectory'][-1][0], ori_sources[0]['trajectory'][-1][1]
            rotation_matrix = rotation_matrix_from_vector(x, y)
            future_delta =  transform_point(future_delta, rotation_matrix)
            future_delta = future_delta / (np.linalg.norm(future_delta) + 1e-8)
            future_delta_str = ','.join([str(round(x, 1)) for x in future_delta])
            
            cur_pos = transform_point(cur_pos, rotation_matrix)
            cur_pos_str = ','.join([str(round(x, 1)) for x in cur_pos])
            
            sources = preprocess_multimodal(copy.deepcopy([e["conversations"] for e in sources]),
                    self.data_args, stage=stage, delta = future_delta_str, cur = cur_pos_str, 
                    use_history_images = self.model_args.use_history_images)

        elif 'image' in sources[0]:
            image_file = self.list_data_dict[i]['image']
            image_folder = self.data_args.image_folder
            processor = self.data_args.image_processor
            
            # convert image type for OCR VQA dataset
            if image_file is not None:
                if 'ocr' in image_file:
                    if not os.path.exists(os.path.join(image_folder, image_file)):
                        image_file = image_file.replace(".jpg", ".png")
                # convert image for VG dataset
                elif 'VG_100K' in image_file:
                    image_file = image_file.replace('VG_100K_2', 'images')
                    image_file = image_file.replace('VG_100K', 'images')
            
            image = Image.open(os.path.join(image_folder, image_file)).convert('RGB')
            if self.data_args.image_aspect_ratio == 'pad':
                def expand2square(pil_img, background_color):
                    width, height = pil_img.size
                    if width == height:
                        return pil_img
                    elif width > height:
                        result = Image.new(pil_img.mode, (width, width), background_color)
                        result.paste(pil_img, (0, (width - height) // 2))
                        return result
                    else:
                        result = Image.new(pil_img.mode, (height, height), background_color)
                        result.paste(pil_img, ((height - width) // 2, 0))
                        return result
                image = expand2square(image, tuple(int(x*255) for x in processor.image_mean))
                image = processor.preprocess(image, return_tensors='pt')['pixel_values'][0]
            else:
                image = processor.preprocess(image, return_tensors='pt')['pixel_values'][0]
            sources = preprocess_multimodal(
                copy.deepcopy([e["conversations"] for e in sources]),
                self.data_args)
        elif 'video' in sources[0]:
            video_file = self.list_data_dict[i]['video']
            
            video_start_idx = self.list_data_dict[i].get('start_idx', 0)
            video_end_idx = self.list_data_dict[i].get('end_idx', -1)
            
            video_folder = self.data_args.video_folder
            video_file = os.path.join(video_folder, video_file)
            suffix = video_file.split('.')[-1]
            if not os.path.exists(video_file):
                print('File {} not exist!'.format(video_file))
            
            if suffix == 'pkl':
                video_info = pickle.load(open(video_file, 'rb'))
                image = torch.from_numpy(video_info['feats'][:, 1:])
                input_prompt = video_info['inputs'].replace('...', '')
                # replace the default image token with multiple tokens
                input_prompt = input_prompt.replace(DEFAULT_IMAGE_TOKEN, 
                                                    DEFAULT_IMAGE_TOKEN * self.data_args.video_token)
                sources, query_prompt = preprocess_multimodal_movie(
                    copy.deepcopy([e["conversations"] for e in sources]),
                    self.data_args, input_prompt)
            else:
                vr = VideoReader(video_file, ctx=cpu(0))
                sample_fps = round(vr.get_avg_fps()/self.data_args.video_fps)
                video_end_idx = len(vr) if video_end_idx == -1 else video_end_idx
                frame_idx = [i for i in range(video_start_idx, video_end_idx, sample_fps)]
                video = vr.get_batch(frame_idx).asnumpy()
                processor = self.data_args.image_processor
                image = processor.preprocess(video, return_tensors='pt')['pixel_values']
                sources = preprocess_multimodal(
                    copy.deepcopy([e["conversations"] for e in sources]),
                    self.data_args)
        else:
            sources = copy.deepcopy([e["conversations"] for e in sources])
                
        has_image = (image is not None)
        data_dict = preprocess(
            sources,
            self.tokenizer,
            has_image=has_image,
            prompt=self.data_args.input_prompt,
            refine_prompt=self.data_args.refine_prompt,
            pred_waypoint=self.model_args.pred_waypoint,
            pred_map_mask=self.model_args.pred_map_mask,
            pred_future_map_mask=self.model_args.pred_future_map_mask,
            num_semantic_map_token=self.model_args.num_semantic_map_token,
            use_mask_prompt=getattr(self.model_args, 'use_mask_prompt', False),
            map_mask_prompt_text=getattr(self.model_args, 'map_mask_prompt_text', "First, imagine the current semantic overhead map:"),
            future_map_mask_prompt_text=getattr(self.model_args, 'future_map_mask_prompt_text', "Finally, imagine the future semantic map after executing actions:"))
        
        if 'prompt' in data_dict:
            prompt = data_dict['prompt']
        else:
            prompt = None
        
        if suffix == 'pkl':
            prompt = [query_prompt]

        if isinstance(i, int):
            data_dict = dict(input_ids=data_dict["input_ids"][0],
                             labels=data_dict["labels"][0])
        if 'image_feature_path' in ori_sources[0]:
            data_dict['image'] = image
            trajectory_data = np.array(ori_sources[0]['trajectory'])
            history_waypoint = trajectory_data[0:frame_num, 0:3]
            waypoint = trajectory_data[frame_num:min(ori_sources[0]['length'], frame_num + 7), 0:3]
            if len(waypoint) == 0:
                waypoint = np.array([history_waypoint[-1] for i in range(7)])
            elif len(waypoint) < 7:
                waypoint = np.array([waypoint[i] if i < len(waypoint) else waypoint[-1] for i in range(7)])

            waypoint = waypoint - history_waypoint[-1]
            x, y = ori_sources[0]['trajectory'][-1][0], ori_sources[0]['trajectory'][-1][1]
            rotation_matrix = rotation_matrix_from_vector(x, y)
            history_waypoint = transform_point(history_waypoint, rotation_matrix)
            waypoint = transform_point(waypoint, rotation_matrix)
            
            orientation = trajectory_data[frame_num-1, 3:6].astype(np.float64).copy()
            theta = np.arctan2(y, x) 
            orientation[2] = orientation[2] - theta  
            orientation[2] = (orientation[2] + np.pi) % (2 * np.pi) - np.pi  
            
            use_angle = True
            if use_angle:
                waypoint = waypoint2angle(waypoint)
            
            data_dict['history_waypoint'] = torch.tensor(history_waypoint).view(-1)
            data_dict['waypoint'] = torch.tensor(waypoint[0]).view(-1)
            data_dict['orientation'] = torch.tensor(orientation.astype(np.float32)).view(-1)
            data_dict['is_help'] = torch.tensor(assist).view(-1)
            
            map_folder_name = 'topdown_map_4views_local_align_traj' if getattr(self.model_args, 'use_aligned_topdown_map', False) else 'topdown_map_4views_local'
            if self.model_args.pred_map_mask:
                frame_str = str(5*(frame_num - 1)).zfill(6)

                semantic_map_mask_path = os.path.join(traj_dir, map_folder_name, f'{frame_str}_mask.npy')
                
                # 0=background，1-19=semantics
                semantic_map_mask_np = np.load(semantic_map_mask_path)  # (224, 224, 1)
                semantic_map_mask_np = semantic_map_mask_np.squeeze(-1)  # (224, 224)
                semantic_map_mask = torch.from_numpy(semantic_map_mask_np).long()  # (224, 224)
                
                data_dict['semantic_map_mask'] = semantic_map_mask
            
            #  0=background, 1=traj
            if self.model_args.pred_next_waypoint_mask:
                frame_str = str(5*(frame_num - 1)).zfill(6)

                next_waypoint_mask_path = os.path.join(traj_dir, map_folder_name, f'{frame_str}_trajectory_mask.npy')
                next_waypoint_mask_np = np.load(next_waypoint_mask_path)  # (224, 224, 1)
                next_waypoint_mask_np = next_waypoint_mask_np.squeeze(-1)  # (224, 224)
                next_waypoint_mask = torch.from_numpy(next_waypoint_mask_np).long()  # (224, 224)
                
                data_dict['next_waypoint_mask'] = next_waypoint_mask
            
            if self.model_args.pred_future_map_mask:
                future_map_steps_ahead = getattr(self.model_args, 'future_map_steps_ahead', 10)
                future_frame_num = frame_num + future_map_steps_ahead
                mask_files = [f for f in os.listdir(os.path.join(traj_dir, map_folder_name)) 
                            if f.endswith('trajectory_mask.npy')]
                max_frame = len(mask_files)

                if future_frame_num > max_frame:
                    future_frame_num = max_frame
                
                frame_str = str(5*(future_frame_num - 1)).zfill(6)
                    
                future_map_mask_path = os.path.join(traj_dir, map_folder_name, f'{frame_str}_mask.npy')
                
                # 0=background，1-19=semantics
                future_map_mask_np = np.load(future_map_mask_path)  # (224, 224, 1)
                future_map_mask_np = future_map_mask_np.squeeze(-1)  # (224, 224)
                future_map_mask = torch.from_numpy(future_map_mask_np).long()  # (224, 224)
                
                data_dict['future_map_mask'] = future_map_mask
            
        elif 'start_frame' in ori_sources[0]:
            data_dict['image'] = image
            data_dict['history_waypoint'] = torch.tensor(ori_sources[0]['history_waypoints']).view(-1)
            data_dict['waypoint'] = torch.tensor(ori_sources[0]['future_waypoints']).view(-1)
            data_dict['end'] = torch.tensor(int(ori_sources[0]['is_end'])).view(-1)
        elif self.data_args.is_multimodal:
            # image does not exist in the data, but the model is multimodal
            crop_size = self.data_args.image_processor.crop_size
            data_dict['image'] = torch.zeros(3, crop_size['height'], crop_size['width'])
        
        # prompt exist in the data
        if prompt is not None:
            data_dict['prompt'] = prompt
        
        return data_dict


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer
    

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances]
                                  for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(labels,
                                                 batch_first=True,
                                                 padding_value=IGNORE_INDEX)
        input_ids = input_ids[:, :self.tokenizer.model_max_length]
        labels = labels[:, :self.tokenizer.model_max_length]
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )
        if 'image' in instances[0]:
            images = [instance['image'] for instance in instances]
            # TODO: maybe all list is a good thing
            if all(x is not None and x.shape == images[0].shape for x in images) and len(images) > 1 and images[0].shape[-1] < 100:
                batch['images'] = torch.stack(images)
            else:
                batch['images'] = images

        if 'prompt' in instances[0]:
            batch['prompts'] = [instance['prompt'] for instance in instances]
        
        if 'waypoint' in instances[0]:
            batch['waypoints'] = torch.stack([instance['waypoint'] for instance in instances])
            batch['historys'] = [instance['history_waypoint'] for instance in instances]
        
        if 'orientation' in instances[0]:
            batch['orientations'] = torch.stack([instance['orientation'] for instance in instances])
        
        if 'end' in instances[0]:
            batch['ends'] = torch.stack([instance['end'] for instance in instances]).squeeze()
        
        if 'semantic_map_mask' in instances[0]:
            batch['semantic_map_masks'] = torch.stack([instance['semantic_map_mask'] for instance in instances])
        
        if 'next_waypoint_mask' in instances[0]:
            batch['next_waypoint_masks'] = torch.stack([instance['next_waypoint_mask'] for instance in instances])

        if 'future_map_mask' in instances[0]:
            batch['future_map_masks'] = torch.stack([instance['future_map_mask'] for instance in instances])
         
        return batch


def make_supervised_data_module(tokenizer: transformers.PreTrainedTokenizer,
                                data_args,
                                model_args) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    train_dataset = LazySupervisedDataset(tokenizer=tokenizer,
                                data_path=data_args.data_path,
                                data_args=data_args,
                                model_args=model_args)
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset,
                eval_dataset=None,
                data_collator=data_collator)


def train():
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Set local_rank early so rank0_print works
    local_rank = training_args.local_rank
    
    # ------------------------------------------------------------
    # Select attention mechanism based on use_custom_causal_mask parameter
    # ------------------------------------------------------------
    if model_args.use_custom_causal_mask:
        from llamavid.train.llama_attn_monkey_patch import replace_llama_attn_with_common_attn
        replace_llama_attn_with_common_attn()
        rank0_print("Using custom causal mask (common attention)")
    else:
        from llamavid.train.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
        replace_llama_attn_with_flash_attn()
        rank0_print("Using flash attention")
    
    # ------------------------------------------------------------
    # Set wandb run name to basename of output_dir for consistency
    # ------------------------------------------------------------
    try:
        run_name = os.path.basename(os.path.normpath(training_args.output_dir))
        if hasattr(training_args, 'run_name'):
            training_args.run_name = run_name
        os.environ["WANDB_NAME"] = run_name
    except Exception:
        pass
    # ------------------------------------------------------------
    # Set random seed for reproducibility
    # ------------------------------------------------------------
    seed = training_args.seed  # Default is 42 from TrainingArguments
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rank0_print(f"Random seed set to {seed} for reproducibility")
    # ------------------------------------------------------------
    compute_dtype = (torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))
    bnb_model_from_pretrained_args = dict(
        torch_dtype=(torch.float32 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32)),
    )
    if training_args.bits in [4, 8]:
        from transformers import BitsAndBytesConfig
        bnb_model_from_pretrained_args.update(dict(
            device_map={"": training_args.device},
            load_in_4bit=training_args.bits == 4,
            load_in_8bit=training_args.bits == 8,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=training_args.bits == 4,
                load_in_8bit=training_args.bits == 8,
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=training_args.double_quant,
                bnb_4bit_quant_type=training_args.quant_type # {'fp4', 'nf4'}
            )
        ))

    config = transformers.AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
    orig_rope_scaling = getattr(config, "rope_scaling", None)
    if orig_rope_scaling is None:
        orig_rope_scaling = {"factor": 1}

    orig_rope_scaling_factor = orig_rope_scaling["factor"] if "factor" in orig_rope_scaling.keys() else 1
    orig_ctx_len = getattr(config, "max_position_embeddings", None)
    if orig_ctx_len:
        orig_ctx_len *= orig_rope_scaling_factor
        if training_args.model_max_length > orig_ctx_len:
            scaling_factor = float(math.ceil(training_args.model_max_length / orig_ctx_len))
            config.rope_scaling = {"type": "linear", "factor": scaling_factor}

    model = LlavaLlamaAttForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        use_angle_and_norm_loss=model_args.use_angle_and_norm_loss,
        pred_waypoint=model_args.pred_waypoint,
        pred_map_mask=model_args.pred_map_mask,
        pred_future_map_mask=model_args.pred_future_map_mask,
        semantic_map_size=model_args.semantic_map_size,
        num_semantic_map_token=model_args.num_semantic_map_token,
        patch_size=model_args.patch_size,
        semantic_map_mask_loss_scale=model_args.semantic_map_mask_loss_scale,
        num_semantic_map_mask_classes=model_args.num_semantic_map_mask_classes,
        semantic_map_mask_decoder_depth=model_args.semantic_map_mask_decoder_depth,
        semantic_map_mask_class_weights=model_args.semantic_map_mask_class_weights,
        random_zero_map_mask_token_embed=model_args.random_zero_map_mask_token_embed,
        random_zero_map_mask_token_embed_prob=model_args.random_zero_map_mask_token_embed_prob,
        pred_next_waypoint_mask=model_args.pred_next_waypoint_mask,
        next_waypoint_mask_loss_scale=model_args.next_waypoint_mask_loss_scale,
        next_waypoint_mask_class_weights=model_args.next_waypoint_mask_class_weights,
        bert_type=model_args.bert_type,
        pretrain_qformer=model_args.pretrain_qformer,
        use_trajectory_direction_constraint=model_args.use_trajectory_direction_constraint,
        trajectory_direction_constraint_loss_scale=model_args.trajectory_direction_constraint_loss_scale,
        config=config,
        cache_dir=training_args.cache_dir,
        **bnb_model_from_pretrained_args
    )
    model.config.use_cache = False
    # Ensure use_custom_causal_mask is set in model config (for attention analysis during training)
    model.config.use_custom_causal_mask = getattr(model_args, 'use_custom_causal_mask', False)
    
    if model_args.freeze_backbone:
        model.model.requires_grad_(False)

    if training_args.bits in [4, 8]:
        from peft import prepare_model_for_kbit_training
        model.config.torch_dtype=(torch.float32 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=training_args.gradient_checkpointing)

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model
        total_layers = getattr(model.config, "num_hidden_layers", 32)
        layers_to_transform = [i for i in range(total_layers)]
        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            target_modules=find_all_linear_names(model),
            layers_to_transform=layers_to_transform, 
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias,
            task_type="CAUSAL_LM",
        )
        if training_args.bits == 16:
            if training_args.bf16:
                model.to(torch.bfloat16)
        
        rank0_print("Adding LoRA adapters...")
        model = get_peft_model(model, lora_config)
        
        if model_args.pretrain_checkpoint_path is not None:
            checkpoint_path = model_args.pretrain_checkpoint_path
            adapter_path = os.path.join(checkpoint_path, 'adapter_model.bin')
            if os.path.exists(adapter_path):
                rank0_print(f"Loading pretrained LoRA weights from {adapter_path}")
                device = next(model.parameters()).device
                adapter_weights = torch.load(adapter_path, map_location=device)
                model.load_state_dict(adapter_weights, strict=False)
                rank0_print("Loaded adapter_model.bin")

    if 'mpt' in model_args.model_name_or_path:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right"
        )
    else:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right",
            use_fast=False,
        )

    if model_args.version == "v0":
        if tokenizer.pad_token is None:
            smart_tokenizer_and_embedding_resize(
                special_tokens_dict=dict(pad_token="[PAD]"),
                tokenizer=tokenizer,
                model=model,
            )
    elif model_args.version == "v0.5":
        tokenizer.pad_token = tokenizer.unk_token
    else:
        tokenizer.pad_token = tokenizer.unk_token
        if model_args.version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
        else:
            conversation_lib.default_conversation = conversation_lib.conv_templates["vicuna_v1"]

    if model_args.vision_tower is not None:
        model.get_model().initialize_vision_modules(
            model_args=model_args,
            fsdp=training_args.fsdp,
            max_token=training_args.model_max_length
        )
        
        vision_tower = model.get_vision_tower()
        vision_tower.to(dtype=torch.bfloat16 if training_args.bf16 else torch.float16, device=training_args.device)

        data_args.image_processor = vision_tower.image_processor
        data_args.is_multimodal = True

        model.config.image_aspect_ratio = data_args.image_aspect_ratio
        model.config.image_grid_pinpoints = data_args.image_grid_pinpoints

        model.config.tune_mm_mlp_adapter = training_args.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter
        if model_args.tune_mm_mlp_adapter:
            model.requires_grad_(False)
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = True

        model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter
        if training_args.freeze_mm_mlp_adapter:
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = False

        if training_args.bits in [4, 8]:
            model.get_model().mm_projector.to(dtype=compute_dtype, device=training_args.device)

        model.config.mm_use_im_start_end = data_args.mm_use_im_start_end = model_args.mm_use_im_start_end
        training_args.use_im_start_end = model_args.mm_use_im_start_end
        model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
        model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)
        
    smarter_tokenizer_and_embedding_resize(special_tokens_list=['<his_wp>', '<his_img>'], tokenizer=tokenizer, model=model)
      
    model.get_special_token_id({'<his_wp>': tokenizer.encode('<his_wp>')[1], '<his_img>': tokenizer.encode('<his_img>')[1],
                                ',': tokenizer.encode(',')[1], ';': tokenizer.encode(';')[1]})

    # all the attention modules require grad
    model.get_model().initialize_attention_modules(model_args)
    
    # import ipdb;ipdb.set_trace()
    if model_args.pretrain_checkpoint_path is not None:
        checkpoint_path = model_args.pretrain_checkpoint_path
        if not os.path.exists(checkpoint_path):
            raise ValueError(f"Pretrain checkpoint path does not exist: {checkpoint_path}")
        
        rank0_print(f"Loading pretrained weights from {checkpoint_path}")
        device = next(model.parameters()).device
        
        # Load non_lora_trainables.bin
        non_lora_path = os.path.join(checkpoint_path, 'non_lora_trainables.bin')
        if os.path.exists(non_lora_path):
            model.load_state_dict(torch.load(non_lora_path, map_location=device), strict=False)
            rank0_print("Loaded non_lora_trainables.bin")
    
    if training_args.bits in [4, 8]:
        from peft.tuners.lora import LoraLayer
        for name, module in model.named_modules():
            if isinstance(module, LoraLayer):
                if training_args.bf16:
                    module = module.to(torch.bfloat16)
            if 'norm' in name:
                module = module.to(torch.float32)
            if 'lm_head' in name or 'embed_tokens' in name:
                if hasattr(module, 'weight'):
                    if training_args.bf16 and module.weight.dtype == torch.float32:
                        module = module.to(torch.bfloat16)

    data_module = make_supervised_data_module(tokenizer=tokenizer,
                                              data_args=data_args,
                                              model_args=model_args)
    
    if model_args.tune_waypoint_predictor and model_args.pred_waypoint:
        for p in model.waypoint_emb.parameters():
            p.requires_grad = True
        for p in model.waypoints_fc.parameters():
            p.requires_grad = True
        for p in model.waypoints_output.parameters():
            p.requires_grad = True
        for p in model.history_preprocessor.parameters():
            p.requires_grad = True
    
    pred_enabled = model_args.pred_map_mask or  model_args.pred_future_map_mask or model_args.pred_next_waypoint_mask
    for name, param in model.named_parameters():
        if pred_enabled:
            if 'semantic' in name or 'frontcamera' in name or 'future' in name or 'waypoint' in name:
                if model_args.freeze_semantic_map_position_embedding:
                    if 'position_embedding' in name:
                        continue
                param.requires_grad = True
        
        if 'lora' in name:
            param.requires_grad = True
        
        if model_args.unfreeze_qformer:
            if 'vlm_att' in name:
                param.requires_grad = True
                print(f"Unfrozen parameter: {name}")
                
        if param.requires_grad:
            print(f"Parameter name: {name}, Parameter shape: {param.shape}")
    
    model.print_trainable_parameters()
    
    # Check for existing checkpoints
    checkpoint_dirs = sorted(pathlib.Path(training_args.output_dir).glob("checkpoint-*"), 
                           key=lambda x: int(str(x).split('-')[-1]))
    
    trainer = LLaVATrainer(model=model,
                    tokenizer=tokenizer,
                    args=training_args,
                    **data_module)
    
    if checkpoint_dirs:
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    if training_args.lora_enable:
        print("saving model...")
        state_dict = get_peft_state_maybe_zero_3(
            model.named_parameters(), training_args.lora_bias
        )
        non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(
            model.named_parameters()
        )
        if training_args.local_rank == 0 or training_args.local_rank == -1:
            model.config.save_pretrained(training_args.output_dir)
            model.save_pretrained(training_args.output_dir, state_dict=state_dict)
            torch.save(non_lora_state_dict, os.path.join(training_args.output_dir, 'non_lora_trainables.bin'))
        print("saved.")
    else:
        safe_save_model_for_hf_trainer(trainer=trainer,
                                       output_dir=training_args.output_dir)

        
if __name__ == "__main__":
    train()
