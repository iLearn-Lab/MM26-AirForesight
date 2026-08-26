"""
Directly copied the code from https://raw.githubusercontent.com/oobabooga/text-generation-webui/main/modules/llama_attn_hijack.py and made some adjustments
"""

import logging
import math
from typing import Optional, Tuple

import torch
import transformers.models.llama.modeling_llama
from torch import nn

from llamavid.constants import (
    WAYPOINT_LABEL_TOKEN,
    SEMANTIC_MAP_MASK_LABEL_TOKEN,
    FRONTCAMERA_DEPTH_LABEL_TOKEN,
    FRONTCAMERA_SEMANTIC_MASK_LABEL_TOKEN,
    FUTURE_MAP_MASK_LABEL_TOKEN,
    AUXILIARY_WAYPOINT_FOR_MAP_LABEL_TOKEN,
    STAGE_LABEL_TOKEN,
    STUDENT_WAYPOINT_LABEL_TOKEN,
)


def generate_custom_causal_mask(labels, seq_len, waypoint_see_front_sem_mask=True):
    """生成自定义causal mask，支持特殊token的注意力控制和随机掩码
    
    Args:
        labels: [bsz, seq_len] label tensor
        seq_len: 序列长度
        mask_ratio: 随机掩码比例用于数据增强
        waypoint_see_front_sem_mask: waypoint是否能看到front_sem_mask
    
    Returns:
        attention_bias: [bsz, seq_len, seq_len] attention mask (0可见，-inf不可见)
    """
    bsz = labels.shape[0]
    device = labels.device
    
    # 基本causal mask: 下三角矩阵
    causal_mask = torch.triu(
        torch.full((seq_len, seq_len), float('-inf'), device=device, dtype=torch.float32), 
        diagonal=1
    ).unsqueeze(0).expand(bsz, -1, -1).clone()  # [bsz, seq_len, seq_len]
    
    # 识别特殊token位置
    waypoint_mask = (labels == WAYPOINT_LABEL_TOKEN)  # [bsz, seq_len]
    map_mask_mask = (labels == SEMANTIC_MAP_MASK_LABEL_TOKEN)
    depth_mask = (labels == FRONTCAMERA_DEPTH_LABEL_TOKEN)
    front_sem_mask = (labels == FRONTCAMERA_SEMANTIC_MASK_LABEL_TOKEN)
    future_map_mask = (labels == FUTURE_MAP_MASK_LABEL_TOKEN)
    auxiliary_waypoint_mask = (labels == AUXILIARY_WAYPOINT_FOR_MAP_LABEL_TOKEN)  # [bsz, seq_len]
    student_waypoint_mask = (labels == STUDENT_WAYPOINT_LABEL_TOKEN)  # [bsz, seq_len]
    stage_mask = (labels == STAGE_LABEL_TOKEN)  # [bsz, seq_len]
    
    # 所有预测token和观测token的mask
    pred_mask = map_mask_mask | depth_mask | front_sem_mask | future_map_mask  # [bsz, seq_len]
    # 根据参数决定waypoint能看到哪些obs tokens
    if waypoint_see_front_sem_mask:
        obs_mask = front_sem_mask | depth_mask | map_mask_mask | future_map_mask  # [bsz, seq_len]
    else:
        obs_mask = depth_mask | map_mask_mask | future_map_mask  # [bsz, seq_len] waypoint不看front_sem_mask
    fd_mask = front_sem_mask | depth_mask  # [bsz, seq_len]
    # 辅助waypoint只能看到map tokens（map_mask_mask和future_map_mask）
    map_tokens_mask = map_mask_mask | future_map_mask  # [bsz, seq_len]

    # import ipdb;ipdb.set_trace()
    # 规则1: 预测token互相不可见 (预测token之间不能互相attend)
    pred_to_pred_mask = pred_mask.unsqueeze(2) & pred_mask.unsqueeze(1)  # [bsz, seq_len, seq_len]
    causal_mask.masked_fill_(pred_to_pred_mask, float('-inf'))
    
    # 规则2: waypoint可以看到obs tokens和其他waypoint (并行)
    wp_can_see = waypoint_mask.unsqueeze(2) & obs_mask.unsqueeze(1)  # waypoint看obs
    causal_mask.masked_fill_(wp_can_see, 0.0)
    
    # 规则3: map_mask可以看到frontcamera_mask, depth (并行)
    mm_can_see = map_mask_mask.unsqueeze(2) & fd_mask.unsqueeze(1)  # [bsz, seq_len, seq_len]
    causal_mask.masked_fill_(mm_can_see, 0.0)
    
    # 规则4: future_map_mask可以看到map_mask_mask (并行)
    fm_can_see = future_map_mask.unsqueeze(2) & map_mask_mask.unsqueeze(1)  # [bsz, seq_len, seq_len]
    causal_mask.masked_fill_(fm_can_see, 0.0)
    
    # 规则5: 辅助waypoint token只能看到map tokens（map_mask_mask和future_map_mask）
    # 先把辅助waypoint对应的整行都置为 -inf，再单独把 map tokens 置为 0
    aux_wp_rows = auxiliary_waypoint_mask.unsqueeze(2)  # [bsz, seq_len, 1] -> 这一行是 aux_wp 的 query
    causal_mask.masked_fill_(aux_wp_rows, float('-inf'))
    aux_wp_can_see = auxiliary_waypoint_mask.unsqueeze(2) & map_tokens_mask.unsqueeze(1)  # [bsz, seq_len, seq_len]
    causal_mask.masked_fill_(aux_wp_can_see, 0.0)

    # 规则6: waypoint token 看不到辅助waypoint token
    wp_cannot_see_aux_wp = waypoint_mask.unsqueeze(2) & auxiliary_waypoint_mask.unsqueeze(1)  # [bsz, seq_len, seq_len]
    causal_mask.masked_fill_(wp_cannot_see_aux_wp, float('-inf'))
    # import ipdb;ipdb.set_trace()
    # 规则7: student waypoint 看不到 stage 指令、看不到 waypoint token，其余与 waypoint 相同（可看 obs）
    if student_waypoint_mask.any():
        student_wp_cannot_see = student_waypoint_mask.unsqueeze(2) & (stage_mask | waypoint_mask).unsqueeze(1)
        causal_mask.masked_fill_(student_wp_cannot_see, float('-inf'))
        student_wp_can_see = student_waypoint_mask.unsqueeze(2) & (obs_mask & ~stage_mask & ~waypoint_mask).unsqueeze(1)
        causal_mask.masked_fill_(student_wp_can_see, 0.0)
    
    # import ipdb;ipdb.set_trace()
    # 设置对角线为可见（每个token可以看到自己）
    diagonal_indices = torch.arange(seq_len, device=device)
    causal_mask[:, diagonal_indices, diagonal_indices] = 0.0
    
    return causal_mask


def replace_llama_attn_with_common_attn():
    # import ipdb;ipdb.set_trace()
    transformers.models.llama.modeling_llama.LlamaAttention.forward = common_attn_forward


def common_attn_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    # pylint: disable=duplicate-code
    bsz, q_len, _ = hidden_states.size()

    query_states = (
        self.q_proj(hidden_states)
        .view(bsz, q_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    key_states = (
        self.k_proj(hidden_states)
        .view(bsz, q_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    value_states = (
        self.v_proj(hidden_states)
        .view(bsz, q_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )

    kv_seq_len = key_states.shape[-2]
    if past_key_value is not None:
        kv_seq_len += past_key_value[0].shape[-2]
    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    (
        query_states,
        key_states,
    ) = transformers.models.llama.modeling_llama.apply_rotary_pos_emb(
        query_states, key_states, cos, sin, position_ids
    )
    # [bsz, nh, t, hd]

    if past_key_value is not None:
        # reuse k, v, self_attention
        key_states = torch.cat([past_key_value[0], key_states], dim=2)
        value_states = torch.cat([past_key_value[1], value_states], dim=2)

    past_key_value = (key_states, value_states) if use_cache else None

    # 从config获取labels和mask_ratio（训练时使用自定义mask）
    labels = getattr(self.config, '_temp_labels', None)
    waypoint_see_front_sem_mask = getattr(self.config, '_temp_waypoint_see_front_sem_mask', True)
    
    attn_weights = torch.matmul(
        query_states, key_states.transpose(2, 3)
    ) / math.sqrt(self.head_dim)

    if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
        raise ValueError(
            f"Attention weights should be of size {(bsz * self.num_heads, q_len, kv_seq_len)}, but is"
            f" {attn_weights.size()}"
        )

    # 使用自定义causal mask替换attention_mask
    if labels is not None:
        # 确保推理时不使用mask（已在llava_llama_uav.py中设置）
        custom_mask = generate_custom_causal_mask(labels, q_len, waypoint_see_front_sem_mask)  # [bsz, q_len, q_len]
        attention_mask = custom_mask.unsqueeze(1)  # [bsz, 1, q_len, q_len]
        # import ipdb;ipdb.set_trace()
    
    if attention_mask is not None:
        if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
            raise ValueError(
                f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
            )
        attn_weights = attn_weights + attention_mask
        attn_weights = torch.max(
            attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min)
        )

    # upcast attention to fp32
    attn_weights = nn.functional.softmax(
        attn_weights, dim=-1, dtype=torch.float32
    ).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states)

    if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
        raise ValueError(
            f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
            f" {attn_output.size()}"
        )

    attn_output = attn_output.transpose(1, 2)

    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights, past_key_value