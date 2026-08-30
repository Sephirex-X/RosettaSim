from transformers.modeling_outputs import CausalLMOutputWithPast
from dataclasses import dataclass
from typing import Optional
import torch
@dataclass
class MultiTaskOutput(CausalLMOutputWithPast):
    label: Optional[torch.LongTensor] = None
    motion_loss: Optional[torch.FloatTensor] = None
    remove_loss: Optional[torch.FloatTensor] = None
    insert_loss: Optional[torch.FloatTensor] = None
    insert_yaw_loss: Optional[torch.FloatTensor] = None
    insert_init_motion_loss: Optional[torch.FloatTensor] = None
    insert_type_loss: Optional[torch.FloatTensor] = None
    logits_motion: Optional[torch.FloatTensor] = None
    logits_remove: Optional[torch.FloatTensor] = None
    logits_insert: Optional[torch.FloatTensor] = None
    logits_insert_yaw: Optional[torch.FloatTensor] = None
    logits_type: Optional[torch.FloatTensor] = None