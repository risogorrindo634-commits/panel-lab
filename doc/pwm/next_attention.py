"""04 §2。原型和真实面板共用同一组张量算子。保留已存的独立实验入口。"""
from model.next_attention import (
    D, PERIODS, HEADS, WIDTH, INNER, DROP, RMSNorm, heads, block_mask, factored_mask,
    masked_softmax, BlockAttention, Block, Backbone, last_valid, QueryReadout, TaskHead,
)
