from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

# Use GPT-2 components instead of Qwen2.
from transformers import AutoConfig, AutoModelForCausalLM, Cache, \
                         GPT2Config, GPT2Model, GPT2LMHeadModel

from transformers.modeling_outputs import CausalLMOutputWithPast, BaseModelOutputWithPast
from transformers.generation.utils import GenerateOutput

from ..traffic_arch import TrafficMetaModel, TrafficMetaForCausalLM, IGNORE_INDEX
from ..traffic_arch import AGENT_START_TOKEN_ID
from src.smart.layers import MLPLayer
from src.rosettasim.model.language_model.common import MultiTaskOutput

# GPT-2 configuration.
class TrafficLLMConfig(GPT2Config):
    model_type = "rosettasim"
    def add_new_args(self, key, value):
        setattr(self, key, value)

# Traffic-aware GPT-2 backbone.
class TrafficLLMGPT2Model(TrafficMetaModel, GPT2Model):
    config_class = TrafficLLMConfig

    def __init__(self, config: GPT2Config):
        super(TrafficLLMGPT2Model, self).__init__(config)

# Causal language model built on GPT2LMHeadModel.
class TrafficLLMforCausalLM(GPT2LMHeadModel, TrafficMetaForCausalLM):
    config_class = TrafficLLMConfig
    def __init__(self, config):
        config.tie_word_embeddings = False
        super(GPT2LMHeadModel, self).__init__(config)
        # GPT-2 stores its backbone in self.transformer rather than self.model.
        # Replace the standard GPT2Model with the traffic-aware implementation.
        self.transformer = TrafficLLMGPT2Model(config)
        self.model_parallel = False
        # Keep .model as a compatibility alias; primary logic uses .transformer.
        # Transformers maps GPT2Config.n_embd to hidden_size.
        self.vocab_size = config.vocab_size
        
        # Replace GPT-2's linear head with the traffic MLP head.
        self.motion_head = MLPLayer(
            input_dim=config.hidden_size, hidden_dim=config.hidden_size, output_dim=2048+2
        )
        # Initialize weights and apply final processing
        self.post_init()
        self.loss_type = 'ForMaskedLM'
    def get_attention_mask(self):
        # GPT-2 can infer its causal mask, but this buffer preserves existing behavior.
        return getattr(self, 'attention_mask', None)
    
    @property
    def model(self):
        return self.transformer
    
    def get_model(self):
        # Return the traffic-aware transformer backbone.
        return self.transformer

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None,  # GPT-2 cache is a tuple.
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,  # Supported by newer Transformers versions.
        # <--- self-defined
        tokenized_map: Optional[dict] = None,
        tokenized_agent: Optional[dict] = None,
        **kwargs
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        inference = kwargs.get("inference", False)
        if inputs_embeds is None:
            inputs_embeds, \
            attention_mask, \
            labels, \
            _  = self.prepare_inputs_labels_for_multimodal_noFI_maptoken(
                tokenized_agent,
                tokenized_map,
                inference=inference
            )
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]
        if self.training:
            motion_logits = self.motion_head(hidden_states)  # [batch_size, seq_len, 2050]
            motion_loss =self.loss_function(logits=motion_logits, labels=labels['motion_labels'], vocab_size=2048+2)
            use_map = self.use_map_token()

            insert_logits = None
            insert_loss = None
            insert_yaw_loss = None
            insert_type_loss = None
            total_loss = motion_loss
            factor = 1
            return MultiTaskOutput(
                label = labels,
                loss=total_loss/factor,
                motion_loss=motion_loss,
                remove_loss=None,
                insert_loss=insert_loss,
                insert_yaw_loss=insert_yaw_loss,
                insert_type_loss=insert_type_loss,
                logits=None,
                logits_insert=insert_logits,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )
        else:
            return MultiTaskOutput(
                loss=None,
                logits_motion=self.motion_head(hidden_states),
                logits_insert=None,
                logits_insert_yaw=None,
                logits_type = None,
                past_key_values=outputs.past_key_values,
                hidden_states=hidden_states,
                attentions=outputs.attentions,
            )
        
    @torch.no_grad()
    def manual_generate_efficient(
        self,
        inputs_embeds,
        current_step_2hz,
        start_end: List[int]=None
    ):
        
        attention_mask = torch.ones((inputs_embeds.shape[0], inputs_embeds.shape[1]), dtype=torch.long, device=inputs_embeds.device)
        # Initial forward pass.
        output = self.forward(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=True
        )
        
        past_key_values = output.past_key_values
        
        last_logits = output.logits[:, -1, :]
        last_ids = last_logits.argmax(dim=-1).unsqueeze(-1) # shape: (B, 1)
        
        generated_ids = [last_ids]
        n_generate = 128 * 2 + 2
        n_agent_idx = None

        for _ in range(n_generate):
            if last_ids.item() == self.config.eos_token_id or last_ids.item() == self.config.eos_token_id - 1:
                break

            if last_ids.item() >= AGENT_START_TOKEN_ID:
                n_agent_idx = last_ids - AGENT_START_TOKEN_ID
                if n_agent_idx >= self.tokenized_agent['sampled_pos'].shape[0]:
                    generated_ids.pop(-1)
                    generated_ids.append(torch.tensor([[self.config.eos_token_id-1]], device=last_ids.device))
                    break
                
            next_embedding = self.pseudo_embedding_forward_aug(
                last_token_ids=last_ids,
                n_agent_idx=n_agent_idx,
                current_step=current_step_2hz
            ) 

            new_attention_mask = torch.cat([attention_mask, torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype, device=attention_mask.device)], dim=1)
            
            output = self.forward(
                inputs_embeds=next_embedding,          
                attention_mask=new_attention_mask,     
                use_cache=True,
                past_key_values=past_key_values  
            )
            
            past_key_values = output.past_key_values
            last_logits = output.logits[:, -1, :]
            last_ids = last_logits.argmax(dim=-1).unsqueeze(-1)
            
            generated_ids.append(last_ids)
            attention_mask = new_attention_mask
        
        generated_ids = torch.cat(generated_ids, dim=1)

        return generated_ids

    def maunal_generate(
            self,
            tokenized_map,
            tokenized_agent,
            current_step_2hz

    ):
        inputs_embeds, attention_mask, labels, gnn_style_nagent_idx_batch = self.prepare_inputs_labels_for_multimodal(
            tokenized_agent,
            tokenized_map
        )
        
        output = self.forward(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            tokenized_map=tokenized_map,
            tokenized_agent=tokenized_agent,
            use_cache=False,
        )
        out_index = output.logits.argmax(dim=-1)[attention_mask==1]
        last_ids = out_index[-1].unsqueeze(0).unsqueeze(0)
        generated_ids = [last_ids]
        n_generate = (gnn_style_nagent_idx_batch>=0).sum().item()+2

        for n in range(n_generate):
            if last_ids.item() == self.config.eos_token_id or last_ids.item() == self.config.eos_token_id-1:
                break
            n_agent_idx = gnn_style_nagent_idx_batch[:, n]
            
            next_embedding = self.pseudo_embedding_forward_simpleembd(
                                                        last_token_ids=last_ids,
                                                            n_agent_idx=n_agent_idx,
                                                            current_step=current_step_2hz
                                                            )
            
            new_embeds = torch.cat([inputs_embeds, next_embedding], dim=1)
            new_attention_mask = torch.cat([attention_mask, torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype, device=attention_mask.device)], dim=1)

            output = self.forward(
                inputs_embeds=new_embeds,
                attention_mask=new_attention_mask,
                use_cache=False
            )
            out_index = output.logits.argmax(dim=-1)[new_attention_mask==1]
            last_ids = out_index[-1].unsqueeze(0).unsqueeze(0)

            generated_ids.append(last_ids)
            inputs_embeds = new_embeds
            attention_mask = new_attention_mask
        generated_ids = torch.cat(generated_ids, dim=1)
        return generated_ids
            
            
    def prepare_inputs_for_generation(
        self, 
        input_ids: torch.LongTensor, 
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None, 
        **kwargs
    ) -> dict:
        """
        Connects custom traffic inputs to the `generate` loop.
        """
        tokenized_map = kwargs.get("tokenized_map", None)
        tokenized_agent = kwargs.get("tokenized_agent", None)

        n_step_future_10hz = 80
        n_step_future_2hz = n_step_future_10hz // 5
        step_current_10hz = 11 - 1
        step_current_2hz = step_current_10hz // 5
        
        # Initial generation call: an empty GPT-2 cache marks the first step.
        is_first_step = False
        if past_key_values is None:
            is_first_step = True
        elif isinstance(past_key_values, tuple) and len(past_key_values) == 0:  # Version compatibility.
             is_first_step = True
        # Custom generation may begin without either token IDs or input embeddings.
        
        if is_first_step and tokenized_map is not None:
            
            inputs_embeds, \
            attention_mask, \
            _, \
            self.gnn_style_nagent_idx_batch = self.prepare_inputs_labels_for_multimodal(
                tokenized_agent,
                tokenized_map
            )
            
            last_vali_index = attention_mask.sum(dim=1) - 1
            attention_mask = attention_mask[:, :last_vali_index+1]
            inputs_embeds = inputs_embeds[:, :last_vali_index+1, :]
            self.prompt_length = inputs_embeds.shape[1]

            return {
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "use_cache": kwargs.get("use_cache", True),
            }
        
        # Autoregressive generation.
        else:
            # Assume input_ids already contains only the current step, as in the
            # standard Transformers generation loop.
            
            # Derive the generated-token index from the cache length.
            if past_key_values is not None:
                # GPT2 cache shape: (n_layer, 2, batch, num_heads, seq_len, head_features)
                # Read the sequence length from the first layer key.
                current_seq_len = past_key_values[0][0].shape[-2]
                prompt_and_generated_token_count = current_seq_len
            else:
                prompt_and_generated_token_count = 0 # Should catch in first step
            
            current_token_idx = prompt_and_generated_token_count - self.prompt_length
            
            # Let GPT2LMHeadModel handle input_ids slicing.
            model_inputs = super().prepare_inputs_for_generation(
                input_ids=input_ids,
                past_key_values=past_key_values,
                **kwargs
            )
            
            # Read the most recently generated token.
            last_token_ids = model_inputs.pop("input_ids")
            
            # Extend the attention mask when present.
            if 'attention_mask' in model_inputs:
                model_inputs['attention_mask'] = model_inputs['attention_mask'][:, current_token_idx+1:]
            
            n_agent_idx = self.gnn_style_nagent_idx_batch[:, current_token_idx]

            model_inputs['inputs_embeds'] = self.pseudo_embedding_forward_simpleembd(
                last_token_ids=last_token_ids,
                n_agent_idx=n_agent_idx,
                current_step=step_current_2hz
            )
            return model_inputs

AutoConfig.register("rosettasim", TrafficLLMConfig)
AutoModelForCausalLM.register(TrafficLLMConfig, TrafficLLMforCausalLM)
