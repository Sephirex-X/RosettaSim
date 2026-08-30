from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

# Use Llama imports (TinyLlama uses the Llama architecture)
from transformers import AutoConfig, AutoModelForCausalLM, Cache, DynamicCache, \
                         LlamaConfig, LlamaModel, LlamaPreTrainedModel
from torch.distributions import Categorical
from transformers.modeling_outputs import CausalLMOutputWithPast, BaseModelOutputWithPast
from transformers.generation.utils import GenerateOutput

from ..traffic_arch import TrafficMetaModel, TrafficMetaForCausalLM, IGNORE_INDEX
from ..traffic_arch import AGENT_START_TOKEN_ID, SPECIAL_TOKEN_OFFSET, MAPID_START_TOKEN_ID, AG_SHAPE, SNAP_DIST_THRESHOLD
from dataclasses import dataclass
from src.smart.utils.rollout import topp_sample
from src.rosettasim.model.language_model.common import MultiTaskOutput
from src.smart.layers import MLPLayer

'''
borrow from loss_utils.py in transformers
'''
def fixed_cross_entropy(
    source: torch.Tensor,
    target: torch.Tensor,
    num_items_in_batch: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    **kwargs,
) -> torch.Tensor:
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = nn.functional.cross_entropy(source, target, ignore_index=ignore_index, reduction=reduction, **kwargs)
    if reduction == "sum":
        # just in case users pass an int for num_items_in_batch, which could be the case for custom trainer
        if torch.is_tensor(num_items_in_batch):
            num_items_in_batch = num_items_in_batch.to(loss.device)
        loss = loss / num_items_in_batch
    return loss

def ForCausalLMLoss(
    logits,
    labels,
    vocab_size: int,
    num_items_in_batch: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    shift_labels: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    # Upcast to float if we need to compute the loss to avoid potential precision issues
    logits = logits.float()

    if shift_labels is None:
        # Shift so that tokens < n predict n
        labels = nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()

    # Flatten the tokens
    logits = logits.view(-1, vocab_size)
    shift_labels = shift_labels.view(-1)
    # Enable model parallelism
    shift_labels = shift_labels.to(logits.device)
    loss = fixed_cross_entropy(logits, shift_labels, num_items_in_batch, ignore_index, **kwargs)
    return loss

class TrafficLLMLlamaConfig(LlamaConfig):
    model_type = "rosettasim_llama"
    def add_new_args(self, key, value):
        setattr(self, key, value)

class TrafficLLMLlamaInnerModel(TrafficMetaModel, LlamaModel):
    config_class = TrafficLLMLlamaConfig

    def __init__(self, config: LlamaConfig):
        super(TrafficLLMLlamaInnerModel, self).__init__(config)

class TrafficLLMLlamaForCausalLM(LlamaModel, TrafficMetaForCausalLM):
    config_class = TrafficLLMLlamaConfig

    def __init__(self, config):
        # Initialize parent class (LlamaModel)
        # Note: We initialize LlamaModel here as the base, but we will store the actual inner model 
        # (which mixes in TrafficMetaModel) in self.model, similar to standard ForCausalLM structures.
        super(LlamaModel, self).__init__(config)
        
        # Instantiate the inner model
        self.model = TrafficLLMLlamaInnerModel(config)
        
        self.vocab_size = config.vocab_size
        
        # Custom heads
        self.motion_head = MLPLayer(
            input_dim=config.hidden_size, hidden_dim=config.hidden_size, output_dim=2048+2
        )
        self.insert_head = MLPLayer(
            input_dim=config.hidden_size, hidden_dim=config.hidden_size, output_dim=1961+1
        )
        self.yaw_head = MLPLayer(
            input_dim=config.hidden_size, hidden_dim=config.hidden_size, output_dim=120
        )
        self.type_head = MLPLayer(
            input_dim=config.hidden_size, hidden_dim=config.hidden_size, output_dim=4
        )
        
        # Initialize weights and apply final processing
        self.post_init()

    def get_attention_mask(self):
        return self.attention_mask
    
    def get_model(self):
        return self.model

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None, 
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None, 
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
            assert labels is not None, "Labels must be provided during training."

            motion_logits = self.motion_head(hidden_states)  # [batch_size, seq_len, 2050]
            motion_loss = self.loss_function(logits=motion_logits, labels=labels['motion_labels'], vocab_size=2048+2)
            use_map = self.use_map_token()
            if use_map:
                insert_logits = self.insert_head(hidden_states)  # [batch_size, seq_len, 3001]
                insert_loss = ForCausalLMLoss(logits=insert_logits, labels=labels['insert_labels'], vocab_size=1961+1)

                insert_yaw_logits = self.yaw_head(hidden_states)  # [batch_size, seq_len, 120]
                insert_yaw_loss = self.loss_function(logits=insert_yaw_logits, labels=labels['insert_yaw_labels'], vocab_size=120)
            
                insert_type_loss = self.loss_function(logits=self.type_head(hidden_states), labels=labels['insert_type_labels'], vocab_size=4)

                total_loss = insert_loss + motion_loss + insert_yaw_loss + insert_type_loss
                factor = 4
            else:
                insert_logits = None
                insert_loss = None
                insert_yaw_loss = None
                insert_type_loss = None
                total_loss = motion_loss
                factor = 1
            return MultiTaskOutput(
                label=labels,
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
                # logits_remove=self.remove_head(hidden_states),
                logits_insert=self.insert_head(hidden_states),
                logits_insert_yaw=self.yaw_head(hidden_states),
                logits_type=self.type_head(hidden_states),
                # logits_insert_init_motion=self.init_motion_head(hidden_states),
                past_key_values=outputs.past_key_values,
                hidden_states=hidden_states,
                attentions=outputs.attentions,
            )

    @torch.no_grad()
    def manual_generate_efficient(
        self,
        output,
        attention_mask,
        insert_embedding=None,
        insert_mask=None,
    ):
        remove_start = 1 + SPECIAL_TOKEN_OFFSET  # 2049
        insert_start = 9998
        eos = 9999
        # Get initial KV cache
        past_key_values = output.past_key_values

        # 3. Get the first token to generate (from the last logit of the prompt)
        last_logits = output.logits_motion[:, -1, :] 
        n_agent = last_logits.shape[0] 
        last_ids = last_logits.argmax(dim=-1).unsqueeze(-1) # shape: (B, 1), here B=1
        
        generated_ids = [last_ids.clone()]
        n_generate = 100 # for safety for now
        n_agent_idx = None
        agent_count = 0
        max_agent_num = 5
        
        if last_ids.item() == remove_start:
            mode = 'insert'
            selected_head = 'type'
            generated_ids.append(torch.tensor([[insert_start]], device=last_ids.device))
            last_ids[0] = insert_start
        else:
            # raise ValueError('Generation must start with remove_start token.')
            print('Warning: Generation not start with remove_start token, force to start insert mode.')
            mode = 'insert'
            selected_head = 'type'
            generated_ids[0] = torch.tensor([[remove_start]], device=last_ids.device)
            generated_ids.append(torch.tensor([[insert_start]], device=last_ids.device))
            last_ids[0] = insert_start
        
        new_type = []
        new_heading = []
        
        checkpoint = None
        retry_count = 0
        max_retries = 0
        
        while True:
            if mode == 'insert' and selected_head == 'type':
                checkpoint = {
                    'past_key_values': past_key_values,
                    'last_ids': last_ids,
                    'attention_mask': attention_mask,
                    'generated_ids_len': len(generated_ids),
                    'agent_count': agent_count
                }
                retry_count = 0
                
            if mode == 'remove':
                if last_ids.item() == remove_start:
                    next_embedding = self.sp_token_emb[1].unsqueeze(0).unsqueeze(0)  # shape: (1, 1, hidden_size)
                elif last_ids.item() == insert_start:
                    mode = 'insert'
                    next_embedding = self.sp_token_emb[2].unsqueeze(0).unsqueeze(0)  # shape: (1, 1, hidden_size)
                else:
                    remove_agent_ids = last_ids
                    next_embedding = self.get_model().motion_projector[0].agent_num_emb(remove_agent_ids)
            elif mode == 'insert':
                if last_ids.item() == insert_start and selected_head == 'type':
                    next_embedding = self.sp_token_emb[1].unsqueeze(0).unsqueeze(0)  # shape: (1, 1, hidden_size)
                    insert_count_embedding = self.get_model().insert_count_embedding(torch.tensor(agent_count, device=last_ids.device)).unsqueeze(0).unsqueeze(0)  # shape: (1, 1, hidden_size)
                    sos_embedding = self.sp_token_emb[2].unsqueeze(0).unsqueeze(0) + insert_count_embedding  # shape: (1, 1, hidden_size)
                    insert_embedding_local = insert_embedding.transpose(0, 1)  # shape: (1, n_token, hidden_size)
                    insert_embedding_local = insert_embedding_local[insert_mask].unsqueeze(0)  # shape: (1, n_insert, hidden_size)
                    next_embedding = torch.cat([next_embedding, insert_embedding_local, sos_embedding], dim=1)  # shape: (1, 1+map, hidden_size)
                    new_attention_mask = torch.cat([attention_mask, torch.ones_like(next_embedding[:, :, 0])], dim=1)

                elif last_ids.item() == eos:
                    break
                elif selected_head == 'type':
                    insert_count_embedding = self.get_model().insert_count_embedding(torch.tensor(agent_count, device=last_ids.device)).unsqueeze(0).unsqueeze(0)
                    sos_embedding = self.sp_token_emb[2].unsqueeze(0).unsqueeze(0)
                    next_embedding = sos_embedding + insert_count_embedding
                elif selected_head == 'grid':
                    type_token_id = last_ids
                    type_embedding = self.get_model().insert_ag_type_embedding(type_token_id.long())
                    next_embedding = type_embedding + insert_count_embedding
                elif selected_head == 'heading':
                    map_token_id = last_ids
                    grid_embedding = self.get_map_id_embedding(map_token_id)
                    insert_grid_pos = self.get_model().grid_tokenizer.grid[map_token_id].to(self.dtype)
                    grid_local_pos_embedding = self.get_model().occ_embedding(insert_grid_pos)
                    next_embedding = grid_embedding + grid_local_pos_embedding + insert_count_embedding + type_embedding

            else:
                raise ValueError(f'Unknown generation mode: {mode}')
            
            if last_ids.item() != insert_start:
                new_attention_mask = torch.cat([attention_mask, torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype, device=attention_mask.device)], dim=1)

            output = self.forward(
                inputs_embeds=next_embedding.to(self.dtype),          
                attention_mask=new_attention_mask,     
                use_cache=True,
                past_key_values=past_key_values,
                inference=True
                # output_attentions=True
            )
            
            # 7. Update status
            past_key_values = output.past_key_values # Get *new* KV cache (B, num_heads, L+n+1, D_head)
            
            if mode == 'remove':
                last_logits = output.logits_remove[:, -1, :]
            elif mode == 'insert' and selected_head == 'type':
                last_logits = output.logits_type[:, -1, :]
                selected_type = last_logits.argmax(dim=-1)

                if selected_type.item() == 3:
                    last_ids = torch.tensor([[eos]], device=last_ids.device)
                    generated_ids.append(last_ids)
                    break
                last_ids = selected_type.unsqueeze(-1)
                generated_ids.append(selected_type.unsqueeze(-1))
                # switch to insert mode
                selected_head = 'grid'
            elif mode == 'insert' and selected_head == 'grid':
                last_logits = output.logits_insert[:, -1, :]
                if retry_count == 0:
                    selected_grid = last_logits.argmax(dim=-1).unsqueeze(-1)
                else:
                    selected_grid = topp_sample(last_logits, temp=1.0).unsqueeze(-1)
                last_ids = selected_grid
                generated_ids.append(selected_grid)
                # switch to heading head
                selected_head = 'heading'
            elif mode == 'insert' and selected_head == 'heading':
                last_logits = output.logits_insert_yaw[:, -1, :]
                if retry_count == 0:
                    selected_heading = last_logits.argmax(dim=-1).unsqueeze(-1)
                else:
                    selected_heading = topp_sample(last_logits, temp=1.0).unsqueeze(-1)
                last_ids = selected_heading
                generated_ids.append(selected_heading)
                agent_count +=1
                # switch to insert mode
                selected_head = 'type'
                
                #! debug collision detection
                from src.rosettasim.eval.utils import compute_distance_query_to_objects
                new_inserted_grid_pos = self.get_model().grid_tokenizer.grid[selected_grid]  # (n_insert, 2)
                new_inserted_heading = self.get_model().grid_tokenizer.decode_heading(selected_heading)  # (n_insert, )
                new_bbox = torch.zeros((new_inserted_grid_pos.shape[0], 5), device=new_inserted_grid_pos.device)
                new_bbox[:, 0:2] = new_inserted_grid_pos  # x, y
                new_bbox[:, 2:4] = torch.tensor(AG_SHAPE[selected_type.item()][0:2], device=new_bbox.device)
                new_bbox[:, 4] = new_inserted_heading  # yaw
                current_bbox = self.current_bbox if agent_count==1 else current_bbox_tmp
                
                collision_matrix = compute_distance_query_to_objects(
                    query_box=new_bbox,
                    scene_boxes=current_bbox,
                )
                # if any collision happens
                if collision_matrix.any() or agent_count > max_agent_num:
                    if retry_count < max_retries:
                        # backtrack
                        # print(f'Collision detected, backtracking... retry {retry_count+1}')
                        past_key_values = checkpoint['past_key_values']
                        last_ids = checkpoint['last_ids']
                        attention_mask = checkpoint['attention_mask']
                        generated_ids = generated_ids[:checkpoint['generated_ids_len']]
                        agent_count = checkpoint['agent_count']
                        selected_head = 'type'
                        retry_count += 1
                        continue

                    # print('Collision detected or too many agents inserted, ending generation.')
                    last_ids = torch.tensor([[eos]], device=last_ids.device)
                    generated_ids=generated_ids[:-3]  # remove last inserted type, grid, heading
                    generated_ids.append(last_ids)
                    break
                else:
                    # update temperary bbox in model
                    current_bbox_tmp = torch.cat([current_bbox, new_bbox], dim=0)
            else:
                raise ValueError(f'Unknown generation mode: {mode}')

            attention_mask = new_attention_mask # update attention mask for next loop
        if last_ids.item() != eos:
            print('Warning: Generation did not end with EOS token.')
            generated_ids.append(torch.tensor([[eos]], device=last_ids.device))
        generated_ids = torch.cat(generated_ids, dim=1).flatten() # shape: (n_generated, )
        # decode into remove agent ids and generated map token ids
        remove_idx = (generated_ids == remove_start).nonzero(as_tuple=True)[0]
        insert_idx = (generated_ids == insert_start).nonzero(as_tuple=True)[0]
        eos_idx = (generated_ids == eos).nonzero(as_tuple=True)[0]
        if len(remove_idx)==0 or len(insert_idx)==0 or len(eos_idx)==0:
            raise ValueError('Generated sequence missing special tokens.', generated_ids)
        remove_ag_ids = generated_ids[remove_idx + 1: insert_idx]
        insert_ag_closet_ids = generated_ids[insert_idx + 1: eos_idx]
        new_type = insert_ag_closet_ids[0::3]
        insert_ag_closet_ids_ = insert_ag_closet_ids[1::3]
        new_heading = insert_ag_closet_ids[2::3]
        return generated_ids, remove_ag_ids, insert_ag_closet_ids_, new_type, new_heading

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
            # labels=labels
        )
        out_index = output.logits.argmax(dim=-1)[attention_mask==1]
        init_out_index = out_index.clone()
        
        last_ids = out_index[-1].unsqueeze(0).unsqueeze(0)  # shape: (1, 1)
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
            
            # !if we don't have padding issues, just put in the end
            new_embeds = torch.cat([inputs_embeds, next_embedding], dim=1)
            new_attention_mask = torch.cat([attention_mask, torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype, device=attention_mask.device)], dim=1)

            output = self.forward(
                inputs_embeds=new_embeds,
                attention_mask=new_attention_mask,
                use_cache=False
            )
            out_index = output.logits.argmax(dim=-1)[new_attention_mask==1]
            last_ids = out_index[-1].unsqueeze(0).unsqueeze(0)  # shape: (1, 1)

            generated_ids.append(last_ids)
            inputs_embeds = new_embeds
            attention_mask = new_attention_mask
        generated_ids = torch.cat(generated_ids, dim=1)  # shape: (1, n_generated)
        return generated_ids
            
    def prepare_inputs_for_generation(
        self, 
        input_ids: torch.LongTensor, 
        past_key_values: Optional[Cache] = None, 
        **kwargs
    ) -> dict:
        """
        This method is key to connecting custom input and the `generate` loop.
        """
        # <--- Get our custom input from kwargs
        tokenized_map = kwargs.get("tokenized_map", None)
        tokenized_agent = kwargs.get("tokenized_agent", None)

        n_step_future_10hz = 80  # 80
        n_step_future_2hz = n_step_future_10hz // 5  # 16
        step_current_10hz = 11 - 1  # 10
        step_current_2hz = step_current_10hz // 5  # 2
        
        # --- Stage 1: Initial Call ("Priming" Step) ---
        # Check if it is the first call by whether `past_key_values` exists
        if past_key_values.get_seq_length()==0:
            
            inputs_embeds, \
            attention_mask, \
            _, \
            self.gnn_style_nagent_idx_batch = self.prepare_inputs_labels_for_multimodal(
            tokenized_agent,
            tokenized_map
            )
            # !!!!! HERE IS A BUG !!!!!! if you don't maually adjust the padding token, it will put padding token's output as input_ids
            last_vali_index = attention_mask.sum(dim=1) - 1
            attention_mask = attention_mask[:, :last_vali_index+1]
            inputs_embeds = inputs_embeds[:, :last_vali_index+1, :]
            self.prompt_length = inputs_embeds.shape[1]
            
            return {
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "use_cache": kwargs.get("use_cache", True),
            }
        
        # --- Stage 2: Autoregressive Loop ---
        else:
            # If `past_key_values` exists, we are generating subsequent tokens.
            # In this case, we no longer need `tokenized_map` and `tokenized_agent`.
            # We revert to standard behavior: only use the latest generated `input_ids`.
            # Call parent method to handle standard slicing and cache packing.
            
            prompt_and_generated_token_count = past_key_values.get_seq_length()
            current_token_idx = prompt_and_generated_token_count - self.prompt_length
            model_inputs = super().prepare_inputs_for_generation(
                input_ids=input_ids,
                past_key_values=past_key_values,
                **kwargs
            )
            
            # maually takes out the last token's embedding
            last_token_ids = model_inputs.pop("input_ids") # shape: (batch_size, 1)
            model_inputs['attention_mask'] = model_inputs['attention_mask'][:,current_token_idx+1:]
            n_agent_idx = self.gnn_style_nagent_idx_batch[:, current_token_idx]  # shape: (batch_size, )

            model_inputs['inputs_embeds'] = self.pseudo_embedding_forward_simpleembd(last_token_ids=last_token_ids,
                                                                n_agent_idx=n_agent_idx,
                                                                current_step=step_current_2hz
                                                                )
            return model_inputs

AutoConfig.register("rosettasim_llama", TrafficLLMLlamaConfig)
AutoModelForCausalLM.register(TrafficLLMLlamaConfig, TrafficLLMLlamaForCausalLM)


def plot_full_attention(attention_tensor, layer_idx=0, head_idx=None):
    """
    attention_tensor: [1, 14, 87, 259]
    head_idx: If None, display the average of 14 heads
    """
    from matplotlib import pyplot as plt
    import seaborn as sns
    # 1. Extract data and convert to Numpy
    # shape: [14, 87, 259]
    layer_attn = attention_tensor[0].detach().cpu()
    
    if head_idx is None:
        # Strategy A: Average over all heads [87, 259]
        data_to_plot = torch.mean(layer_attn, dim=0).numpy()
        title = f"Layer {layer_idx} - Average Attention (87x259)"
    else:
        # Strategy B: Extract specific head [87, 259]
        data_to_plot = layer_attn[head_idx].numpy()
        title = f"Layer {layer_idx}, Head {head_idx} - Full Attention (87x259)"

    # 2. Plot settings
    # Since 259 is much longer than 87, adjust canvas ratio to 15:5
    plt.figure(figsize=(18, 6))
    
    # 3. Draw heatmap
    # vmin/vmax suggested to be around 0 to 0.1, otherwise colors might be too faint due to Softmax long tail effect
    sns.heatmap(data_to_plot, cmap='magma', xticklabels=20, yticklabels=10)

    plt.title(title)
    plt.xlabel('Key Tokens (Total Context: 259)')
    plt.ylabel('Query Tokens (Current Input: 87)')
    
    # Mark history interval and current interval
    plt.axvline(x=259-87, color='white', linestyle='--', label='End of History / Start of Current')
    plt.legend()
    plt.savefig(f'attention_layer{layer_idx}_head{head_idx if head_idx is not None else "avg"}.png', dpi=600)
    plt.close()
