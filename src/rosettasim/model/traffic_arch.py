from abc import ABC, abstractmethod
from typing import Dict, List

import torch
import torch.nn as nn

from .projector.builder import build_projector
from omegaconf import DictConfig
from src.smart.utils import transform_to_local
from torch.nn.utils.rnn import pad_sequence
from torch.amp import autocast
from src.rosettasim.model.layers import MLPEmbedding
from src.rosettasim.model.tokenizer.spatial_tokenizer import Attr_Tokenizer

IGNORE_INDEX=-100
AGENT_START_TOKEN_ID = 2052 # 2052 means the agent in ID 0 will be remove
MAPID_START_TOKEN_ID = 2563 # 2563 means the map in ID 0 
SPECIAL_TOKEN_OFFSET = 2048
AG_SHAPE = [[4.3, 1.8, 1.0], [0.5, 0.5, 1.0], [1.9, 0.5, 1.0]]
SNAP_DIST_THRESHOLD=3.0  # meters
KEYS = ['motion_projector', 'map_projector', 'motion_enc']
insert_state_idx = 2  
remove_state_idx = 3

grid_tokenizer = Attr_Tokenizer(grid_range=150, grid_interval=3, radius=75, angle_interval=3)
grid_tokenizer._prepare_grid()

class TrafficMetaModel:
    def __init__(self, config):
        super(TrafficMetaModel, self).__init__(config)
        self.grid_tokenizer = grid_tokenizer
        # this is for loading from pretrained model, not standard qwen initialization
        for key in KEYS:
            if getattr(config, key, None) is None:
                continue
            setattr(config, key, DictConfig(getattr(config, key)))
            setattr(self, key, build_projector(config, key))

        self.special_token_embedding = nn.Embedding(4, config.hidden_size)  # 4 special tokens
        self.occ_embedding = MLPEmbedding(2, config.hidden_size)
        self.occ_heading_embedding = nn.Embedding(120, config.hidden_size) # 120 bins for heading
        self.insert_count_embedding = nn.Embedding(512, config.hidden_size)  # max 20 insertions per step
        self.insert_ag_type_embedding = nn.Embedding(3, config.hidden_size)  # max 3 types of agents
    def initialize_modules(self, model_args, fsdp=None):
        # This should only called during training
        self.vocab_size = model_args.vocab_size
        for key in KEYS:
            if getattr(model_args, key, None) is not None:
                setattr(self, key, build_projector(model_args, key))


class TrafficMetaForCausalLM(ABC):
    @abstractmethod
    def get_model(self):
        pass

    def init_enc_inference(self, tokenized_agent):
        return self.get_model().motion_enc[0].encoder.agent_encoder.init_inference(tokenized_agent)
    
    def enc_inference_step(self, **kwargs):
        return self.get_model().motion_enc[0].encoder.agent_encoder.inference_step(**kwargs)
    
    def update_enc_embedding(self, **kwargs):
        return self.get_model().motion_enc[0].encoder.agent_encoder.update_embedding(**kwargs)
    
    def get_map_feature_from_motion_enc(self, tokenized_map):
        model = self.get_model().motion_enc[0].encoder.map_encoder.to(torch.float32)
        return model(tokenized_map=tokenized_map)
    
    def get_map_feature(self, tokenized_map):
        # model = self.get_model().map_projector[0].to(torch.float32)
        model = self.get_model().motion_enc[0].encoder.map_encoder.to(torch.float32)
        return model(tokenized_map=tokenized_map)
    
    def get_map_id_embedding(self, map_ids: torch.Tensor):
        model = self.get_model().map_projector[2]
        return model(map_ids)
    
    def project_map_feature_to_llm_dim(self, feature: torch.Tensor):
        model = self.get_model().map_projector[1].to(torch.float32)
        return model(feature["pt_token_ori"])

    def get_motion_embedding_net(self):
        return self.get_model().motion_projector[0]

    def get_motion_feature(self, **kwargs):
        model = self.get_model().motion_projector[0].to(torch.float32)
        return model(**kwargs)

    def get_motion_enc_feature(self, **kwargs):
        model =self.get_model().motion_enc[0].to(torch.float32)
        return model(**kwargs)

    def project_motion_enc_feature_to_llm_dim(self, feature: torch.Tensor):
        model = self.get_model().motion_enc[1].to(torch.float32)
        return model(feature)


    def project_motion_feature_to_llm_dim(self, feature: torch.Tensor):
        model = self.get_model().motion_projector[1].to(torch.float32)
        return model(feature)
    def update_future_steps(self, num_future_steps: int):
        self.get_model().motion_enc[0].encoder.agent_encoder.update_future_steps(num_future_steps)
    
    def update_current_collision_info(self, pos_a, head_a, pred_valid, current_step_2hz):
        pos_cur = pos_a[:, current_step_2hz]  # (n_agent, 2)
        
        # Calculate global velocity
        if current_step_2hz > 0:
            vel_cur_global = (pos_a[:, current_step_2hz] - pos_a[:, current_step_2hz-1]) * 2.0  # (n_agent, 2)
        else:
            vel_cur_global = torch.zeros_like(pos_cur)

        heading_cur = head_a[:, current_step_2hz]  # (n_agent, )
        pos_cur_local, heading_cur_local = transform_to_local(
            pos_cur.unsqueeze(0), # 1, n_agent, 2
            heading_cur.unsqueeze(0), # 1, n_agent
            pos_cur[0:1], # 1, 2
            heading_cur[0:1] # 1,
        )
        
        # Transform velocity to local frame
        # We need to rotate the velocity vector by -heading_cur[0:1] (ego heading)
        ego_heading = heading_cur[0:1] # (1,)
        cos_h = torch.cos(-ego_heading)
        sin_h = torch.sin(-ego_heading)
        # vel_cur_global shape (n_agent, 2)
        vel_cur_local_x = vel_cur_global[:, 0] * cos_h - vel_cur_global[:, 1] * sin_h
        vel_cur_local_y = vel_cur_global[:, 0] * sin_h + vel_cur_global[:, 1] * cos_h
        vel_cur_local = torch.stack([vel_cur_local_x, vel_cur_local_y], dim=-1) # (n_agent, 2)

        # (x, y, w, l, yaw)
        collision_bbox = torch.zeros((pos_a.shape[0], 5), device=pos_a.device)  # n_agent, 4
        collision_bbox[:, 0:2] = pos_cur_local  # n_agent, 2
        collision_bbox[:, 4] = heading_cur_local  # n_agent,
        collision_bbox[:, 2] = 1.8  # w
        collision_bbox[:, 3] = 4.3  # l
        
        collision_bbox_valid = collision_bbox[pred_valid[:, current_step_2hz]]  # n_agent, 5
        vel_cur_valid = vel_cur_local[pred_valid[:, current_step_2hz]] # n_agent, 2
        
        self.register_buffer('current_bbox', collision_bbox_valid, persistent=False)
        self.register_buffer('current_vel', vel_cur_valid, persistent=False)

    def use_map_token(self):
        return hasattr(self.get_model(), 'map_projector')
    def register_sp_token_emb(self, device):
        self.sp_token_emb = self.get_model().special_token_embedding(torch.tensor([0,1,2,3], device=device))  # [4, hidden_size]
    

    def prepare_all_label_inputs_labels_for_insert(self, state_idx ,ag_pos, ag_heading, device, n_step):
        """
            Args:
                state_idx: Tensor, [n_agent_b, n_step], the state index of each agent at each timestep
                ag_pos: Tensor, [n_agent_b, n_step, 2], the global position of the agent
                ag_heading: Tensor, [n_agent_b, n_step], the heading of the agent
                n_step: int, the total timestep
            return: 
                insert_agent_feat: Tensor, [n_remove_agent +1, n_step-1, hidden_size], the features for remove agents with special tokens
                insert_agent_attn_mask: Tensor, [n_remove_agent +1, n_step-1], the attention mask for remove agents with special tokens
                insert_agent_labels: Tensor, [n_remove_agent +1, n_step-1], the labels for remove agents with special tokens
        """
        eos_token_idx = 3  # 2051
        insert_token_idx = 2
        agent_state_next = state_idx[:, 1:]  # [n_agent_b, n_step-1]
        # sos_token_emb = self.sp_token_emb[insert_token_idx].reshape(1,1,-1).repeat(1, n_step-1,1)  # [1, n_step-1, hidden_size]
        # formulate t+1 index
        insert_type_index = []
        insert_grid_index = []
        insert_yaw_index = []
        insert_grid_attn_mask = []
        input_embedding_sequence_all = []
        index_rel_heading_map = []
        index_map = []
        for t in range(agent_state_next.shape[-1]):
            index, _ = self.get_model().grid_tokenizer.encode_pos(x = ag_pos[:, t+1], y=ag_pos[0:1, t+1], theta_y=torch.pi/2 + ag_heading[0:1, t+1])  # [n_agent_b,]
            rel_ag_heading = ag_heading[:, t+1] - ag_heading[0:1, t+1]
            yaw_index = self.get_model().grid_tokenizer.encode_heading(rel_ag_heading)  # [n_agent_b,]
            index_rel_heading_map.append(yaw_index)
            index_map.append(index)
            enter_index = torch.nonzero(agent_state_next[:, t] == insert_state_idx, as_tuple=False).squeeze(-1)  # [n_inserted]
            enter_num = enter_index.shape[0]
            # the label sequence looks like [-100, (type_1, grid_token_1, yaw_token_1), (type_2, grid_token_2, yaw_token_2), ..., eos, padding]
            # the type_head sequence.       [-100, (type_1,     -100.        -100    ), (type_2,     -100.        -100    ), ..., eos, padding]
            # the grid_head sequence.       [-100, (  -100, grid_token_1,    -100    ), (  -100, grid_token_2,    -100    ), ...,-100, padding]
            # the yaw_head sequence.        [-100, (  -100,     -100.    , yaw_token_1),(  -100,     -100.    , yaw_token_2),...,-100, padding]
            # the embedding seq is.         [sos,  (type_1, grid_token_1,     sos.   ), (type_2, grid_token_2,     sos.   ), ..., eos, padding]
            # agent count embedding         [ 0.      0.          0            1            1.        1.           2.      , ..., Nan, padding]      
            # the label sequence looks like [-100, eos, padding] if no insertion
            # the type_head sequence.       [-100, eos, padding] if no insertion
            # the grid_head sequence.       [-100, -100, padding] if no insertion
            # the yaw_head sequence.        [-100, -100, padding] if no insertion
            # the embedding seq is.         [sos,  eos,  padding] if no insertion
            '''
                label_sequence = torch.zeros((enter_num, 3), device=device).long()
                label_sequence[:, 0] = self.agent_type_[enter_index]  # type
                label_sequence[:, 1] = index[enter_index]
                label_sequence[:, 2] = yaw_index[enter_index]
                label_sequence = label_sequence.reshape(-1)  # [n_inserted *3]
                insert_seq_label.append(label_sequence)
            '''
            insert_type_seq = torch.ones((enter_num, 3), device=device).long() * IGNORE_INDEX
            insert_type_seq[:, 0] = self.agent_type_[enter_index]  # type
            insert_type_seq = insert_type_seq.reshape(-1)
            # expand -100 at front and eos at end
            insert_type_seq = torch.concat([
                torch.ones((1,), device=device).long() * IGNORE_INDEX,  # for the special token
                insert_type_seq,
                torch.ones((1,), device=device).long() * 3  # eos
            ], dim=0)
            insert_type_index.append(insert_type_seq)  # [1 + n_inserted *3 + 1]

            insert_grid_seq = torch.ones((enter_num, 3), device=device).long() * IGNORE_INDEX
            insert_grid_seq[:, 1] = index[enter_index]
            insert_grid_seq = insert_grid_seq.reshape(-1)
            insert_grid_seq = torch.concat([
                torch.ones((1,), device=device).long() * IGNORE_INDEX,  # for the special token
                insert_grid_seq,
                torch.ones((1,), device=device).long() * IGNORE_INDEX  # eos
            ], dim=0)
            insert_grid_index.append(insert_grid_seq)  # [1 + n_inserted *3 + 1]

            insert_yaw_seq = torch.ones((enter_num, 3), device=device).long() * IGNORE_INDEX
            insert_yaw_seq[:, 2] = yaw_index[enter_index]
            insert_yaw_seq = insert_yaw_seq.reshape(-1)
            insert_yaw_seq = torch.concat([
                torch.ones((1,), device=device).long() * IGNORE_INDEX,  # for the special token
                insert_yaw_seq,
                torch.ones((1,), device=device).long() * IGNORE_INDEX  # eos
            ], dim=0)
            insert_yaw_index.append(insert_yaw_seq)  # [1 + n_inserted *3 + 1]
            insert_count = torch.arange(enter_num+1, device=device)
            insert_count_embedding = self.get_model().insert_count_embedding(insert_count.long()) # [n_inserted+1, hidden_size]

            sos_token_emb = self.sp_token_emb[insert_token_idx].reshape(1,-1).repeat(enter_num,1)  # [n_inserted, hidden_size]

            type_embedding = self.get_model().insert_ag_type_embedding(self.agent_type_[enter_index].long())  # [n_inserted, hidden_size]

            insert_grid_pos = self.get_model().grid_tokenizer.grid[index[enter_index]]  # [n_inserted, 2]
            grid_local_pos_embedding = self.get_model().occ_embedding(insert_grid_pos)  # [n_inserted, hidden_size]
            grid_index_embedding = self.get_map_id_embedding(index[enter_index])  # [n_inserted, hidden_size]
            
            input_embedding_sequence = torch.zeros((enter_num, 3, self.sp_token_emb.shape[-1]), device=device)  # [n_inserted, 3, hidden_size]

            input_embedding_sequence[:, 0, :] = type_embedding + insert_count_embedding[:-1]  # type + count_id
            input_embedding_sequence[:, 1, :] = grid_index_embedding + grid_local_pos_embedding + type_embedding + insert_count_embedding[:-1]  # grid token + local pos + type + count_id
            input_embedding_sequence[:, 2, :] = sos_token_emb + insert_count_embedding[1:]  # sos + count_id
            input_embedding_sequence = input_embedding_sequence.reshape(-1, self.sp_token_emb.shape[-1])  # [n_inserted *3, hidden_size]
            # insert sos embedding on the front and eos embedding at the end
            input_embedding_sequence = torch.concat([
                self.sp_token_emb[insert_token_idx].reshape(1,-1) + insert_count_embedding[0].reshape(1,-1),  # for the special token
                input_embedding_sequence,
                self.sp_token_emb[eos_token_idx].reshape(1,-1)  # eos
            ], dim=0)  # [1 + n_inserted *3 + 1, hidden_size]
            input_embedding_sequence_all.append(input_embedding_sequence)
            insert_grid_attn_mask.append(torch.ones((1 + enter_num*3 + 1,), device=device))  # [n_inserted]

        index_map = torch.stack(index_map, dim=1)  # [n_agent_b, n_step]
        index_rel_heading_map = torch.stack(index_rel_heading_map, dim=1)  # [n_agent_b, n_step]
        self.register_buffer('index_map', index_map, persistent=False)
        self.register_buffer('index_rel_heading_map', index_rel_heading_map, persistent=False)

        # this is right padding 
        insert_type_labels = pad_sequence(insert_type_index, batch_first=False, padding_value=(IGNORE_INDEX))  # [n_inserted_max, n_step-1]
        insert_grid_labels = pad_sequence(insert_grid_index, batch_first=False, padding_value=(IGNORE_INDEX))  # [n_inserted_max, n_step-1]
        insert_yaw_labels = pad_sequence(insert_yaw_index, batch_first=False, padding_value=(IGNORE_INDEX))  #   [n_inserted_max, n_step-1]

        insert_grid_attn_mask = pad_sequence(insert_grid_attn_mask, batch_first=False, padding_value=0)  # [n_inserted_max, n_step-1]
        input_seq_feat = pad_sequence(input_embedding_sequence_all, batch_first=False, padding_value=0.0)  # [n_inserted_max, n_step-1, hidden_size]


        return input_seq_feat, insert_grid_labels, insert_grid_attn_mask.bool(), insert_yaw_labels, insert_type_labels

    def prepare_inputs_labels_for_multimodal_noFI_maptoken(
            self, 
            tokenized_agent: Dict[str, torch.Tensor],
            tokenized_map: Dict[str, torch.Tensor],
            inference: bool=False,
            start_end: List[int]=None):
        
        device = tokenized_agent['sampled_idx'].device
        self.register_sp_token_emb(device=device)
        use_map = self.use_map_token()
        model_dtype = next(self.model.parameters()).dtype
        self.tokenized_agent = tokenized_agent
        

        label = tokenized_agent['gt_idx'] # [n_agent, n_step]
        mask = tokenized_agent["valid_mask"] # [n_agent, n_step]

        head_a = tokenized_agent["sampled_heading"]
        n_agent, n_step = head_a.shape

        with autocast(device_type="cuda", enabled=False):
            feat_a, agent_ids_emb = self.get_motion_feature(tokenized_agent=tokenized_agent, start_end=start_end)
            motion_enc_feat_a_dict = self.get_motion_enc_feature(tokenized_agent=tokenized_agent, tokenized_map=tokenized_map)
            motion_enc_feat_a = motion_enc_feat_a_dict['feat_a']
            feat_a = self.project_motion_feature_to_llm_dim(feat_a+agent_ids_emb)
            motion_enc_feat_a = self.project_motion_enc_feature_to_llm_dim(motion_enc_feat_a)+agent_ids_emb
            if use_map:
                map_feature = self.get_map_feature(tokenized_map)  # [n_map, hidden_size]
                map_feature = self.project_map_feature_to_llm_dim(map_feature)

        batch_s = tokenized_agent["batch"]  # [n_agent]

        batch_pl = tokenized_map["batch"]  # [n_map]
        threshold = 75  # meters
        feature_batch = []
        attention_mask_batch = []
        label_motion_batch =[]
        label_insert_batch =[]
        label_insert_yaw_batch =[]
        label_insert_type_batch =[]
        batch_size = batch_s.max()+1
        for batch_idx in range(batch_size):
            motion_enc_feat_a_ = motion_enc_feat_a[batch_s==batch_idx]  # [n_agent_b, n_step, hidden_size]
            feat_a_ = feat_a[batch_s==batch_idx]  # [n_agent_b, n_step, hidden_size]
            motion_enc_feat_a_ = motion_enc_feat_a_[:,:-1] # 0-->17

            feat_a_ = feat_a_[:, :-1] # 0-->17
            

            mask_ =  mask[batch_s==batch_idx]

            agent_attention_mask_ = mask_.clone()
            agent_attention_mask_ = agent_attention_mask_[:, :-1] # remove the first timestep
            
            training_mask = tokenized_agent['train_mask']
            training_mask_ = training_mask[batch_s==batch_idx] # (A, )
            label_ = label[batch_s==batch_idx]
            agent_type_= tokenized_agent["type"][batch_s==batch_idx]
            self.register_buffer('agent_type_', agent_type_, persistent=False)
            self.register_buffer('label_org_', label_, persistent=False)
            # sort label
            # label_ = label_[sorted_index, torch.arange(n_step, device=device).unsqueeze(0).repeat(n_agent_b,1)]  # [n_agent_b, n_step]
            label_[~mask_] = IGNORE_INDEX
            # putting training mask
            label_[~training_mask_.unsqueeze(1).repeat(1, n_step)] = IGNORE_INDEX
            # label_org_ = label_.clone()
            label_ = label_[:, 1:].clone()  # remove the first timestep    
            state_idx = tokenized_agent['state_idx'][batch_s==batch_idx]
            if use_map:
                ego_mask = tokenized_agent['ego_mask'][batch_s==batch_idx]  # [ag, ]
                map_pos = tokenized_map["position"][batch_pl==batch_idx]  #[npl, 2]
                map_heading = tokenized_map["orientation"][batch_pl==batch_idx]  #[npl, ]
                road_type = tokenized_map['pl_type'][batch_pl==batch_idx]
                ag_pos = tokenized_agent['sampled_pos'][batch_s==batch_idx]
                ag_heading = tokenized_agent['sampled_heading'][batch_s==batch_idx]
                ego_pos = ag_pos[ego_mask] # (1, 18, 2)
                map_feature_b = map_feature[batch_pl==batch_idx]  # [npl, hidden_size]

                map_pos_rel = map_pos.unsqueeze(1) - ego_pos  # (npl, 18, 2)
                map_pos_rel_dist = torch.norm(map_pos_rel, dim=-1)  # (npl, 18)

                type_mask = road_type == 0 # 0 is centerline  # (npl, )
                dist_mask = map_pos_rel_dist < threshold  # (npl, 18)
                from ops.nms import nms_cpp
                nms_mask = nms_cpp.nms_2d(map_pos.cpu(), 3.0).to(dist_mask.device)  # (npl, )
                type_nms_mask = (type_mask & nms_mask) # (npl,)

                final_map_mask = type_nms_mask.unsqueeze(1) & dist_mask  # (npl, 18)

                insert_agent_feat, \
                insert_agent_labels, \
                insert_agent_attn_mask, \
                insert_yaw_labels, \
                insert_type_labels = self.prepare_all_label_inputs_labels_for_insert(
                    state_idx=state_idx,
                    ag_pos=ag_pos,
                    ag_heading=ag_heading,
                    device=device,
                    n_step=n_step
                )

                index_map = getattr(self, 'index_map', None) # [n_agent_b, n_step-1]
                index_rel_heading_map = getattr(self, 'index_rel_heading_map', None) # [n_agent_b, n_step-1]
                if index_map is not None:
                    grid_pts = self.get_model().grid_tokenizer.grid  # [n_grid, 2]
                    cur_grid_pos = grid_pts[index_map].clone()  # [n_agent_b, n_step-1, 2]
                    grid_feature_embedding = self.get_model().occ_embedding(cur_grid_pos)  # (n_agent_b, n_step-1, hidden_size)
                    agent_ids_emb_ = agent_ids_emb[batch_s==batch_idx]
                    grid_id_embeding = self.get_map_id_embedding(index_map)  # [n_agent_b, n_step-1, hidden_size]
                    heading_id_embeding = self.get_model().occ_heading_embedding(index_rel_heading_map)  # [n_agent_b, n_step-1, hidden_size]
                    grid_feature_embedding += grid_id_embeding + heading_id_embeding + agent_ids_emb_
                    # we don't want those grid tokens that are far away from ego to be attended to
                    ag_pos_rel = ag_pos - ego_pos  # (n_agent_b, 18, 2)
                    ag_pos_rel_dist = torch.norm(ag_pos_rel, dim=-1)  # (n_agent_b, 18)
                    grid_dist_mask = ag_pos_rel_dist < threshold  # (n_agent_b, 18)
                    grid_dist_mask = grid_dist_mask[:, 1:] 
                    grid_attn_mask = mask_[:,1:] & (state_idx[:,1:]==1) & grid_dist_mask  # (n_agent_b, n_step-1)

                else:
                    raise ValueError("index_map is not found, please check the code.")
                final_map_mask = final_map_mask[:, 1:]  # (npl, n_step-1)
                for t in range(agent_attention_mask_.shape[-1]):
                    motion_enc_feat_a_t = motion_enc_feat_a_[:, t][agent_attention_mask_[:, t]] # n_agent_t, hidden_size
                    feat_a_t = feat_a_[:, t][agent_attention_mask_[:, t]] # n_agent_t, hidden_size
                    sos_feature_t = self.sp_token_emb[1].reshape(1,-1) # 1, hidden_size， 1: remove_token_idx
                    grid_feature_embedding_t = grid_feature_embedding[:, t][grid_attn_mask[:, t]] # n_grid_t, hidden_size
                    insert_agent_feat_t = insert_agent_feat[:, t][insert_agent_attn_mask[:, t].bool()] # n_insert_agent_t, hidden_size
                    map_feature_t = map_feature_b[final_map_mask[:, t]]  # n_selected_map_t, hidden_size
                    map_pos_t = map_pos[final_map_mask[:, t]]  # n_selected_map_t, 2
                    index_map_grid, _ = self.get_model().grid_tokenizer.encode_pos(
                        x = map_pos_t, 
                        y=ag_pos[0:1, t+1], 
                        theta_y=torch.pi/2 + ag_heading[0:1, t+1]
                    )  # n_selected_map_t,
                    map_id_emb_t = self.get_map_id_embedding(index_map_grid.long())  # n_selected_map_t, hidden_size

                    map_heading_t = map_heading[final_map_mask[:, t]]  # n_selected_map_t,
                    rel_map_heading_t = map_heading_t - ag_heading[0:1, t+1]  # n_selected_map_t,
                    index_map_yaw_grid = self.get_model().grid_tokenizer.encode_heading(
                        heading=rel_map_heading_t,
                    )  # n_selected_map_t,
                    map_heading_emb_t = self.get_model().occ_heading_embedding(index_map_yaw_grid.long())  # n_selected_map_t, hidden_size
                    map_feature_t = map_feature_t + map_id_emb_t + map_heading_emb_t
                    feature_t = [motion_enc_feat_a_t, feat_a_t, sos_feature_t, map_feature_t, grid_feature_embedding_t, insert_agent_feat_t]
                    feature_t = torch.cat(feature_t, dim=0)  # n_total_t,
                    feature_batch.append(feature_t)
                    n_agent_t = motion_enc_feat_a_t.shape[0]
                    n_insert_agent_t = insert_agent_feat_t.shape[0]
                    n_grid_t = grid_feature_embedding_t.shape[0]
                    n_map_t = map_feature_t.shape[0]
                    label_t = label_[:, t][agent_attention_mask_[:, t]]
                    motion_label_ =  torch.cat(
                        [
                            torch.ones((n_agent_t)).long().to(label.device)*IGNORE_INDEX,
                            label_t,
                            torch.ones((1)).long().to(label.device)*2049, # 2049
                            torch.ones((n_grid_t+n_insert_agent_t+n_map_t)).long().to(label.device)*IGNORE_INDEX
                        ],
                        dim=0
                    )

                    insert_label_ = torch.cat(
                        [
                            torch.ones((n_grid_t+n_agent_t*2 + 1 + n_map_t)).long().to(label.device)*IGNORE_INDEX,
                            insert_agent_labels[:,t][insert_agent_attn_mask[:, t]]
                        ]
                    )
                    insert_yaw_index_label_ = torch.cat(
                        [
                            torch.ones((n_grid_t+n_agent_t*2 + 1 + n_map_t)).long().to(label.device)*IGNORE_INDEX,
                            insert_yaw_labels[:,t][insert_agent_attn_mask[:, t]]
                        ]
                    )
                    insert_type_label_ = torch.cat(
                        [
                            torch.ones((n_grid_t+n_agent_t*2 + 1 + n_map_t)).long().to(label.device)*IGNORE_INDEX,
                            insert_type_labels[:,t][insert_agent_attn_mask[:, t]]
                        ]
                    )
                    
                    label_motion_batch.append(motion_label_)
                    label_insert_batch.append(insert_label_)
                    label_insert_yaw_batch.append(insert_yaw_index_label_)
                    label_insert_type_batch.append(insert_type_label_)
                    attention_mask_batch.append(torch.ones((feature_t.shape[0],), device=device).long())
            else:
                for t in range(agent_attention_mask_.shape[-1]):
                    motion_enc_feat_a_t = motion_enc_feat_a_[:, t][agent_attention_mask_[:, t]] # n_agent_t, hidden_size
                    feat_a_t = feat_a_[:, t][agent_attention_mask_[:, t]] # n_agent_t, hidden_size
                    sos_feature_t = self.sp_token_emb[1].reshape(1,-1) # 1, hidden_size， 1: remove_token_idx
                    feature_t = [motion_enc_feat_a_t, feat_a_t, sos_feature_t]
                    feature_t = torch.cat(feature_t, dim=0)  # n_total_t,
                    feature_batch.append(feature_t)
                    n_agent_t = motion_enc_feat_a_t.shape[0]
                    label_t = label_[:, t][agent_attention_mask_[:, t]]
                    motion_label_ =  torch.cat(
                        [
                            torch.ones((n_agent_t)).long().to(label.device)*IGNORE_INDEX,
                            label_t,
                            torch.ones((1)).long().to(label.device)*2049, # 2049
                        ],
                        dim=0
                    )
                    label_motion_batch.append(motion_label_)
                    attention_mask_batch.append(torch.ones((feature_t.shape[0],), device=device).long())
        merged_feature_seq = pad_sequence(feature_batch, batch_first=True, padding_value=0).to(model_dtype)
        attention_mask = pad_sequence(attention_mask_batch, batch_first=True, padding_value=0).long()
        if use_map:
            label_motion_seq = pad_sequence(label_motion_batch, batch_first=True, padding_value=IGNORE_INDEX).long()
            label_insert_seq = pad_sequence(label_insert_batch, batch_first=True, padding_value=IGNORE_INDEX).long()
            label_insert_yaw_seq = pad_sequence(label_insert_yaw_batch, batch_first=True, padding_value=IGNORE_INDEX).long()
            label_insert_type_seq = pad_sequence(label_insert_type_batch, batch_first=True, padding_value=IGNORE_INDEX).long()
            label_seq = {
                'motion_labels': label_motion_seq,
                'insert_labels': label_insert_seq,
                'insert_yaw_labels': label_insert_yaw_seq,
                'insert_type_labels': label_insert_type_seq,
            }
        else:
            label_motion_seq = pad_sequence(label_motion_batch, batch_first=True, padding_value=IGNORE_INDEX).long()
            label_seq = {
                'motion_labels': label_motion_seq,
            }

        
        return merged_feature_seq, attention_mask, label_seq, None
