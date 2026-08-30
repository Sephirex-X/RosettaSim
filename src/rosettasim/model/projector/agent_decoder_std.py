# Not a contribution
# Changes made by NVIDIA CORPORATION & AFFILIATES enabling <CAT-K> or otherwise documented as
# NVIDIA-proprietary are not a contribution and subject to the following terms and conditions:
# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

from typing import Dict, Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig
# from torch_cluster import radius, radius_graph
from torch_geometric.utils import dense_to_sparse, subgraph
from src.smart.layers import MLPLayer
from src.smart.layers.attention_layer import AttentionLayer
from src.smart.layers.fourier_embedding import FourierEmbedding, MLPEmbedding
from src.smart.utils import (
    angle_between_2d_vectors,
    sample_next_token_traj,
    transform_to_global,
    weight_init,
    wrap_angle,
)

@torch.compiler.disable
def safe_radius_graph(x, r, batch, loop, max_num_neighbors):
    import torch_cluster
    return torch_cluster.radius_graph(
        x=x, 
        r=r, 
        batch=batch, 
        loop=loop, 
        max_num_neighbors=max_num_neighbors
    )
@torch.compiler.disable
def safe_radius(x, y, r, batch_x, batch_y, max_num_neighbors):
    import torch_cluster
    return torch_cluster.radius(
        x=x,
        y=y,
        r=r,
        batch_x=batch_x,
        batch_y=batch_y,
        max_num_neighbors=max_num_neighbors
    )

def update_agent_state(
    next_token_idx,
    next_token_traj_all,
    t,
    step_current_2hz,
    pos_a,
    head_a,
    head_vector_a,
    pred_valid,
    pred_idx=None,
    training=False,
    pred_traj_10hz=None,
    pred_head_10hz=None,
):
    t_now = step_current_2hz - 1 + t
    n_step = t_now + 1

    diff_xy = next_token_traj_all[:, -1, 0] - next_token_traj_all[:, -1, 3]
    next_token_action = torch.cat(
        [
            next_token_traj_all[:, -1].mean(1),
            torch.arctan2(diff_xy[:, [1]], diff_xy[:, [0]]),
        ],
        dim=-1,
    )

    token_traj_global = transform_to_global(
        pos_local=next_token_traj_all.flatten(1, 2),
        head_local=None,
        pos_now=pos_a[:, t_now],
        head_now=head_a[:, t_now],
    )[0].view(*next_token_traj_all.shape)

    if not training and pred_traj_10hz is not None:
        pred_traj_10hz[:, t * 5 : (t + 1) * 5] = token_traj_global[:, 1:].mean(2)
        diff_xy = token_traj_global[:, 1:, 0] - token_traj_global[:, 1:, 3]
        pred_head_10hz[:, t * 5 : (t + 1) * 5] = torch.arctan2(
            diff_xy[:, :, 1], diff_xy[:, :, 0]
        )

    pos_a_next = token_traj_global[:, -1].mean(dim=1)
    diff_xy_next = token_traj_global[:, -1, 0] - token_traj_global[:, -1, 3]
    head_a_next = torch.arctan2(diff_xy_next[:, 1], diff_xy_next[:, 0])
    if pred_idx is not None:
        pred_idx[:, n_step] = next_token_idx

    pred_valid[:, n_step] = pred_valid[:, t_now]
    pos_a = torch.cat([pos_a, pos_a_next.unsqueeze(1)], dim=1)
    head_a = torch.cat([head_a, head_a_next.unsqueeze(1)], dim=1)
    head_vector_a_next = torch.stack(
        [head_a_next.cos(), head_a_next.sin()], dim=-1
    )
    head_vector_a = torch.cat(
        [head_vector_a, head_vector_a_next.unsqueeze(1)], dim=1
    )
    # put the heading & pos_a that are invalid at n_step into 0, for visualization purpose
    # but it will affect the cal of WOSAC metric, only under catk evalation func.
    # head_a = head_a * pred_valid[:, : n_step + 1]
    # pos_a = pos_a * pred_valid[:, : n_step + 1].unsqueeze(-1)
    return (
        next_token_action,
        pos_a,
        head_a,
        head_vector_a,
        pred_valid,
        pred_idx,
    )

class StochasticMotionPrior(nn.Module):
    def __init__(self, embed_dim):
        super(StochasticMotionPrior, self).__init__()
        self.embed_dim = embed_dim
        # for key in ['0', '1', '2']:
        #     setattr(self, f"_{key}_mu", nn.Parameter(torch.zeros(embed_dim)))
        #     setattr(self, f"_{key}_log_var", nn.Parameter(torch.full((embed_dim,), -5.0)))
        self._0_mu = nn.Parameter(torch.zeros(embed_dim))
        self._0_log_var = nn.Parameter(torch.full((embed_dim,), -5.0))
        self._1_mu = nn.Parameter(torch.zeros(embed_dim))
        self._1_log_var = nn.Parameter(torch.full((embed_dim,), -5.0))
        self._2_mu = nn.Parameter(torch.zeros(embed_dim))
        self._2_log_var = nn.Parameter(torch.full((embed_dim,), -5.0))

    def reparameterize(self, mu, log_var):
        """
        Reparameterization: z = mu + std * epsilon.
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, type_idx, is_training=True):
        mu = getattr(self, f"_{type_idx}_mu")
        log_var = getattr(self, f"_{type_idx}_log_var")
        if is_training:
            return self.reparameterize(mu, log_var)
        else:
            return mu
        
class MLPMotionPrior(nn.Module):
    def __init__(self, input_dim=8, num_anchors=32):
        super().__init__()
        # Learn 32 representative eight-dimensional physical action prototypes.
        # self.anchors = nn.Parameter(torch.randn(num_anchors, input_dim))
        
        # Learn type-specific logits over action prototypes.
        # self.veh_logits = nn.Parameter(torch.zeros(num_anchors))
        # self.ped_logits = nn.Parameter(torch.zeros(num_anchors))
        # self.cyc_logits = nn.Parameter(torch.zeros(num_anchors))
        # nn.init.normal_(self.veh_logits, std=0.01)
        # nn.init.normal_(self.ped_logits, std=0.01)
        # nn.init.normal_(self.cyc_logits, std=0.01)
        self.init_embedding = nn.Embedding(3, input_dim)
        
    def forward(self, type_idx, mlp_layer, is_training=True, tau=1):
        """
        type_idx: 0, 1, 2
        """
        return self.init_embedding(torch.tensor(type_idx, device=self.init_embedding.weight.device))
        
class SMARTAgentDecoder(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        num_historical_steps: int,
        num_future_steps: int,
        time_span: Optional[int],
        pl2a_radius: float,
        a2a_radius: float,
        num_freq_bands: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dropout: float,
        hist_drop_prob: float,
        n_token_agent: int,
    ) -> None:
        super(SMARTAgentDecoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_historical_steps = num_historical_steps
        self.num_future_steps = num_future_steps
        self.time_span = time_span if time_span is not None else num_historical_steps
        self.pl2a_radius = pl2a_radius
        self.a2a_radius = a2a_radius
        self.num_layers = num_layers
        self.shift = 5
        self.hist_drop_prob = hist_drop_prob

        input_dim_x_a = 2
        input_dim_r_t = 4
        input_dim_r_pt2a = 3
        input_dim_r_a2a = 3
        input_dim_token = 8

        self.type_a_emb = nn.Embedding(3, hidden_dim)
        # self.bos_a_emb = nn.Embedding(1, hidden_dim)
        self.bos_a_emb = StochasticMotionPrior(embed_dim=hidden_dim)
        self.shape_emb = MLPLayer(3, hidden_dim, hidden_dim)

        self.x_a_emb = FourierEmbedding(
            input_dim=input_dim_x_a,
            hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands,
        )
        self.r_t_emb = FourierEmbedding(
            input_dim=input_dim_r_t,
            hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands,
        )
        self.r_pt2a_emb = FourierEmbedding(
            input_dim=input_dim_r_pt2a,
            hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands,
        )
        self.r_a2a_emb = FourierEmbedding(
            input_dim=input_dim_r_a2a,
            hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands,
        )
        self.token_emb_veh = MLPEmbedding(
            input_dim=input_dim_token, hidden_dim=hidden_dim
        )
        self.token_emb_ped = MLPEmbedding(
            input_dim=input_dim_token, hidden_dim=hidden_dim
        )
        self.token_emb_cyc = MLPEmbedding(
            input_dim=input_dim_token, hidden_dim=hidden_dim
        )
        self.fusion_emb = MLPEmbedding(
            input_dim=self.hidden_dim * 2, hidden_dim=self.hidden_dim
        )

        self.t_attn_layers = nn.ModuleList(
            [
                AttentionLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    dropout=dropout,
                    bipartite=False,
                    has_pos_emb=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.pt2a_attn_layers = nn.ModuleList(
            [
                AttentionLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    dropout=dropout,
                    bipartite=True,
                    has_pos_emb=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.a2a_attn_layers = nn.ModuleList(
            [
                AttentionLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    dropout=dropout,
                    bipartite=False,
                    has_pos_emb=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.token_predict_head = MLPLayer(
            input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=n_token_agent
        )
        self.apply(weight_init)

    def update_future_steps(self, num_future_steps: int):
        self.num_future_steps = num_future_steps

    def agent_token_embedding(
        self,
        agent_token_index,  # [n_agent, n_step]
        trajectory_token_veh,  # [n_token, 8]
        trajectory_token_ped,  # [n_token, 8]
        trajectory_token_cyc,  # [n_token, 8]
        pos_a,  # [n_agent, n_step, 2]
        head_vector_a,  # [n_agent, n_step, 2]
        agent_type,  # [n_agent]
        agent_shape,  # [n_agent, 3]
        inference=False,
    ):
        n_agent, n_step, traj_dim = pos_a.shape
        _device = pos_a.device

        veh_mask = agent_type == 0
        ped_mask = agent_type == 1
        cyc_mask = agent_type == 2
        #  [n_token, hidden_dim]
        agent_token_emb_veh = self.token_emb_veh(trajectory_token_veh)
        agent_token_emb_ped = self.token_emb_ped(trajectory_token_ped)
        agent_token_emb_cyc = self.token_emb_cyc(trajectory_token_cyc)
        agent_token_emb = torch.zeros(
            (n_agent, n_step, self.hidden_dim), device=_device, dtype=pos_a.dtype
        )
        agent_token_emb[veh_mask] = agent_token_emb_veh[agent_token_index[veh_mask]]
        agent_token_emb[ped_mask] = agent_token_emb_ped[agent_token_index[ped_mask]]
        agent_token_emb[cyc_mask] = agent_token_emb_cyc[agent_token_index[cyc_mask]]
        
        bos_mask = (agent_token_index == -1)
        if bos_mask.any():
            
            for t_idx in [0, 1, 2]:
                specific_mask = bos_mask & (agent_type == t_idx).unsqueeze(1)
                
                if specific_mask.any():
                    prior_emb = self.bos_a_emb(
                        t_idx, 
                        is_training=self.training
                    )
                    
                    # Write values into the shared table.
                    agent_token_emb[specific_mask] = prior_emb.expand(specific_mask.sum(), -1)
        
        motion_vector_a = torch.cat(
            [
                pos_a.new_zeros(agent_token_index.shape[0], 1, traj_dim),
                pos_a[:, 1:] - pos_a[:, :-1],
            ],
            dim=1,
        )  # [n_agent, n_step, 2]
        feature_a = torch.stack(
            [
                torch.norm(motion_vector_a[:, :, :2], p=2, dim=-1),
                angle_between_2d_vectors(
                    ctr_vector=head_vector_a, nbr_vector=motion_vector_a[:, :, :2]
                ),
            ],
            dim=-1,
        )  # [n_agent, n_step, 2]
        categorical_embs = [
            self.type_a_emb(agent_type.long()),
            self.shape_emb(agent_shape),
        ]  # List of len=2, shape [n_agent, hidden_dim]

        x_a = self.x_a_emb(
            continuous_inputs=feature_a.view(-1, feature_a.size(-1)),
            categorical_embs=[
                v.repeat_interleave(repeats=n_step, dim=0) for v in categorical_embs
            ],
        )  # [n_agent*n_step, hidden_dim]
        x_a = x_a.view(-1, n_step, self.hidden_dim)  # [n_agent, n_step, hidden_dim]

        feat_a = torch.cat((agent_token_emb, x_a), dim=-1)
        feat_a = self.fusion_emb(feat_a)

        if inference:
            return (
                feat_a,  # [n_agent, n_step, hidden_dim]
                agent_token_emb,  # [n_agent, n_step, hidden_dim]
                agent_token_emb_veh,  # [n_agent, hidden_dim]
                agent_token_emb_ped,  # [n_agent, hidden_dim]
                agent_token_emb_cyc,  # [n_agent, hidden_dim]
                veh_mask,  # [n_agent]
                ped_mask,  # [n_agent]
                cyc_mask,  # [n_agent]
                categorical_embs,  # List of len=2, shape [n_agent, hidden_dim]
            )
        else:
            return feat_a  # [n_agent, n_step, hidden_dim]

    def build_temporal_edge(
        self,
        pos_a,  # [n_agent, n_step, 2]
        head_a,  # [n_agent, n_step]
        head_vector_a,  # [n_agent, n_step, 2],
        mask,  # [n_agent, n_step]
        inference_mask=None,  # [n_agent, n_step]
    ):
        pos_t = pos_a.flatten(0, 1)
        head_t = head_a.flatten(0, 1)
        head_vector_t = head_vector_a.flatten(0, 1)

        if self.hist_drop_prob > 0 and self.training:
            _mask_keep = torch.bernoulli(
                torch.ones_like(mask) * (1 - self.hist_drop_prob)
            ).bool()
            mask = mask & _mask_keep

        if inference_mask is not None:
            mask_t = mask.unsqueeze(2) & inference_mask.unsqueeze(1)
        else:
            mask_t = mask.unsqueeze(2) & mask.unsqueeze(1)

        edge_index_t = dense_to_sparse(mask_t)[0]
        edge_index_t = edge_index_t[:, edge_index_t[1] > edge_index_t[0]]
        edge_index_t = edge_index_t[
            :, edge_index_t[1] - edge_index_t[0] <= self.time_span / self.shift
        ]
        rel_pos_t = pos_t[edge_index_t[0]] - pos_t[edge_index_t[1]]
        rel_pos_t = rel_pos_t[:, :2]
        rel_head_t = wrap_angle(head_t[edge_index_t[0]] - head_t[edge_index_t[1]])
        r_t = torch.stack(
            [
                torch.norm(rel_pos_t, p=2, dim=-1),
                angle_between_2d_vectors(
                    ctr_vector=head_vector_t[edge_index_t[1]], nbr_vector=rel_pos_t
                ),
                rel_head_t,
                edge_index_t[0] - edge_index_t[1],
            ],
            dim=-1,
        )
        r_t = self.r_t_emb(continuous_inputs=r_t, categorical_embs=None)
        return edge_index_t, r_t

    def build_interaction_edge(
        self,
        pos_a,  # [n_agent, n_step, 2]
        head_a,  # [n_agent, n_step]
        head_vector_a,  # [n_agent, n_step, 2]
        batch_s,  # [n_agent*n_step]
        mask,  # [n_agent, n_step]
    ):
        mask = mask.transpose(0, 1).reshape(-1)
        pos_s = pos_a.transpose(0, 1).flatten(0, 1)
        head_s = head_a.transpose(0, 1).reshape(-1)
        head_vector_s = head_vector_a.transpose(0, 1).reshape(-1, 2)
        edge_index_a2a = safe_radius_graph(
            x=pos_s[:, :2],
            r=self.a2a_radius,
            batch=batch_s,
            loop=False,
            max_num_neighbors=300,
        )
        try:
            edge_index_a2a = subgraph(subset=mask, edge_index=edge_index_a2a)[0]
        except:
            import pdb; pdb.set_trace()
        rel_pos_a2a = pos_s[edge_index_a2a[0]] - pos_s[edge_index_a2a[1]]
        rel_head_a2a = wrap_angle(head_s[edge_index_a2a[0]] - head_s[edge_index_a2a[1]])
        r_a2a = torch.stack(
            [
                torch.norm(rel_pos_a2a[:, :2], p=2, dim=-1),
                angle_between_2d_vectors(
                    ctr_vector=head_vector_s[edge_index_a2a[1]],
                    nbr_vector=rel_pos_a2a[:, :2],
                ),
                rel_head_a2a,
            ],
            dim=-1,
        )
        r_a2a = self.r_a2a_emb(continuous_inputs=r_a2a, categorical_embs=None)
        return edge_index_a2a, r_a2a

    def build_map2agent_edge(
        self,
        pos_pl,  # [n_pl, 2]
        orient_pl,  # [n_pl]
        pos_a,  # [n_agent, n_step, 2]
        head_a,  # [n_agent, n_step]
        head_vector_a,  # [n_agent, n_step, 2]
        mask,  # [n_agent, n_step]
        batch_s,  # [n_agent*n_step]
        batch_pl,  # [n_pl*n_step]
    ):
        n_step = pos_a.shape[1]
        mask_pl2a = mask.transpose(0, 1).reshape(-1)
        pos_s = pos_a.transpose(0, 1).flatten(0, 1)
        head_s = head_a.transpose(0, 1).reshape(-1)
        head_vector_s = head_vector_a.transpose(0, 1).reshape(-1, 2)
        pos_pl = pos_pl.repeat(n_step, 1)
        orient_pl = orient_pl.repeat(n_step)
        edge_index_pl2a = safe_radius(
            x=pos_s[:, :2],
            y=pos_pl[:, :2],
            r=self.pl2a_radius,
            batch_x=batch_s,
            batch_y=batch_pl,
            max_num_neighbors=300,
        )
        edge_index_pl2a = edge_index_pl2a[:, mask_pl2a[edge_index_pl2a[1]]]
        rel_pos_pl2a = pos_pl[edge_index_pl2a[0]] - pos_s[edge_index_pl2a[1]]
        rel_orient_pl2a = wrap_angle(
            orient_pl[edge_index_pl2a[0]] - head_s[edge_index_pl2a[1]]
        )
        r_pl2a = torch.stack(
            [
                torch.norm(rel_pos_pl2a[:, :2], p=2, dim=-1),
                angle_between_2d_vectors(
                    ctr_vector=head_vector_s[edge_index_pl2a[1]],
                    nbr_vector=rel_pos_pl2a[:, :2],
                ),
                rel_orient_pl2a,
            ],
            dim=-1,
        )
        r_pl2a = self.r_pt2a_emb(continuous_inputs=r_pl2a, categorical_embs=None)
        return edge_index_pl2a, r_pl2a

    def forward(
        self,
        tokenized_agent: Dict[str, torch.Tensor],
        map_feature: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        mask = tokenized_agent["valid_mask"]
        pos_a = tokenized_agent["sampled_pos"]
        head_a = tokenized_agent["sampled_heading"]
        head_vector_a = torch.stack([head_a.cos(), head_a.sin()], dim=-1)
        n_agent, n_step = head_a.shape
        #! making the agent_token_embedding of the inserted agent at it's insert moment into learnable
        #! since the insert motion is extremely biased!
        state_idx = tokenized_agent['state_idx'].clone()
        # # put those state_idx is 2 at very first into 1
        state_idx[:,0][state_idx[:,0]==2]=1
        insert_mask = state_idx==2 # (n_ag, n_step)
        sampled_idx = tokenized_agent["sampled_idx"].clone()
        # put the sampled_idx of inserted agent into -1 as index
        sampled_idx[insert_mask] = -1
        #! put all into -1 for ablation
        # random_mask = torch.zeros_like(sampled_idx).float().uniform_(0,1)<0.01
        # import pdb; pdb.set_trace()
        # sampled_idx[random_mask] = -1
        #! end 
        # ! get agent token embeddings
        feat_a = self.agent_token_embedding(
            agent_token_index=sampled_idx,  # [n_ag, n_step]
            trajectory_token_veh=tokenized_agent["trajectory_token_veh"],
            trajectory_token_ped=tokenized_agent["trajectory_token_ped"],
            trajectory_token_cyc=tokenized_agent["trajectory_token_cyc"],
            pos_a=pos_a,  # [n_agent, n_step, 2]
            head_vector_a=head_vector_a,  # [n_agent, n_step, 2]
            agent_type=tokenized_agent["type"],  # [n_agent]
            agent_shape=tokenized_agent["shape"],  # [n_agent, 3]
        )  # feat_a: [n_agent, n_step, hidden_dim]
        feat_a_ori = feat_a.clone()
        # ! build temporal, interaction and map2agent edges
        edge_index_t, r_t = self.build_temporal_edge(
            pos_a=pos_a,  # [n_agent, n_step, 2]
            head_a=head_a,  # [n_agent, n_step]
            head_vector_a=head_vector_a,  # [n_agent, n_step, 2]
            mask=mask,  # [n_agent, n_step]
        )  # edge_index_t: [2, n_edge_t], r_t: [n_edge_t, hidden_dim]

        batch_s = torch.cat(
            [
                tokenized_agent["batch"] + tokenized_agent["num_graphs"] * t
                for t in range(n_step)
            ],
            dim=0,
        )  # [n_agent*n_step]
        batch_pl = torch.cat(
            [
                map_feature["batch"] + tokenized_agent["num_graphs"] * t
                for t in range(n_step)
            ],
            dim=0,
        )  # [n_pl*n_step]

        edge_index_a2a, r_a2a = self.build_interaction_edge(
            pos_a=pos_a,  # [n_agent, n_step, 2]
            head_a=head_a,  # [n_agent, n_step]
            head_vector_a=head_vector_a,  # [n_agent, n_step, 2]
            batch_s=batch_s,  # [n_agent*n_step]
            mask=mask,  # [n_agent, n_step]
        )  # edge_index_a2a: [2, n_edge_a2a], r_a2a: [n_edge_a2a, hidden_dim]

        edge_index_pl2a, r_pl2a = self.build_map2agent_edge(
            pos_pl=map_feature["position"],  # [n_pl, 2]
            orient_pl=map_feature["orientation"],  # [n_pl]
            pos_a=pos_a,  # [n_agent, n_step, 2]
            head_a=head_a,  # [n_agent, n_step]
            head_vector_a=head_vector_a,  # [n_agent, n_step, 2]
            mask=mask,  # [n_agent, n_step]
            batch_s=batch_s,  # [n_agent*n_step]
            batch_pl=batch_pl,  # [n_pl*n_step]
        )

        # ! attention layers
        # [n_step*n_pl, hidden_dim]
        feat_map = (
            map_feature["pt_token"].unsqueeze(0).expand(n_step, -1, -1).flatten(0, 1)
        )
        for i in range(self.num_layers):
            feat_a = feat_a.flatten(0, 1)  # [n_agent*n_step, hidden_dim]
            feat_a = self.t_attn_layers[i](feat_a, r_t, edge_index_t)
            # [n_step*n_agent, hidden_dim]
            feat_a = feat_a.view(n_agent, n_step, -1).transpose(0, 1).flatten(0, 1)
            feat_a = self.pt2a_attn_layers[i](
                (feat_map, feat_a), r_pl2a, edge_index_pl2a
            )
            feat_a = self.a2a_attn_layers[i](feat_a, r_a2a, edge_index_a2a)
            feat_a = feat_a.view(n_step, n_agent, -1).transpose(0, 1)

        # ! final mlp to get outputs
        next_token_logits = self.token_predict_head(feat_a)
        return {
            "feat_a_ori": feat_a_ori,  # [n_agent, n_step, hidden_dim]
            "feat_a": feat_a,  # [n_agent, n_step, hidden_dim]
            # action that goes from [(10->15), ..., (85->90)]
            "next_token_logits": next_token_logits[:, 1:-1],  # [n_agent, 16, n_token]
            "next_token_valid": tokenized_agent["valid_mask"][:, 1:-1],  # [n_agent, 16]
            # for step {5, 10, ..., 90} and act [(0->5), (5->10), ..., (85->90)]
            "pred_pos": tokenized_agent["sampled_pos"],  # [n_agent, 18, 2]
            "pred_head": tokenized_agent["sampled_heading"],  # [n_agent, 18]
            "pred_valid": tokenized_agent["valid_mask"],  # [n_agent, 18]
            # for step {5, 10, ..., 90}
            "gt_pos_raw": tokenized_agent["gt_pos_raw"],  # [n_agent, 18, 2]
            "gt_head_raw": tokenized_agent["gt_head_raw"],  # [n_agent, 18]
            "gt_valid_raw": tokenized_agent["gt_valid_raw"],  # [n_agent, 18]
            # or use the tokenized gt
            "gt_pos": tokenized_agent["gt_pos"],  # [n_agent, 18, 2]
            "gt_head": tokenized_agent["gt_heading"],  # [n_agent, 18]
            "gt_valid": tokenized_agent["valid_mask"],  # [n_agent, 18]
        }

    def update_embedding(
        self,
        next_token_idx,
        pos_a,
        head_vector_a,
        feat_a,
        agent_token_emb,
        agent_token_emb_veh,
        agent_token_emb_ped,
        agent_token_emb_cyc,
        veh_mask,
        ped_mask,
        cyc_mask,
        categorical_embs,
        agent_type,
    ):
        agent_token_emb_next = torch.zeros_like(agent_token_emb[:, 0])
        agent_token_emb_next[veh_mask] = agent_token_emb_veh[next_token_idx[veh_mask]]
        agent_token_emb_next[ped_mask] = agent_token_emb_ped[next_token_idx[ped_mask]]
        agent_token_emb_next[cyc_mask] = agent_token_emb_cyc[next_token_idx[cyc_mask]]
        bos_mask = (next_token_idx == -1)
        if bos_mask.any():
            # Map each agent type to its MLP.
            for t_idx in [0, 1, 2]:
                # Select newly inserted agents of this type.
                type_mask = (agent_type == t_idx)
                specific_bos_mask = bos_mask & type_mask
                
                if specific_bos_mask.any():
                    # Inference returns the expected value of the learned distribution.
                    prior_emb = self.bos_a_emb(
                        type_idx=t_idx, 
                        is_training=False  # Use the expectation during inference.
                    )
                    # Write predictions to their corresponding agent slots.
                    agent_token_emb_next[specific_bos_mask] = prior_emb.expand(specific_bos_mask.sum(), -1)

        agent_token_emb = torch.cat(
            [agent_token_emb, agent_token_emb_next.unsqueeze(1)], dim=1
        )

        motion_vector_a = pos_a[:, -1] - pos_a[:, -2]
        x_a = torch.stack(
            [
                torch.norm(motion_vector_a, p=2, dim=-1),
                angle_between_2d_vectors(
                    ctr_vector=head_vector_a[:, -1], nbr_vector=motion_vector_a
                ),
            ],
            dim=-1,
        )
        x_a = self.x_a_emb(continuous_inputs=x_a, categorical_embs=categorical_embs)
        feat_a_next = torch.cat((agent_token_emb_next, x_a), dim=-1).unsqueeze(1)
        feat_a_next = self.fusion_emb(feat_a_next)
        feat_a = torch.cat([feat_a, feat_a_next], dim=1)

        return feat_a, agent_token_emb

    def inference_step(
        self,
        t: int,
        step_current_2hz: int,
        tokenized_agent: Dict[str, torch.Tensor],
        map_feature: Dict[str, torch.Tensor],
        sampling_scheme: DictConfig,
        pos_a: torch.Tensor,
        head_a: torch.Tensor,
        head_vector_a: torch.Tensor,
        pred_valid: torch.Tensor,
        feat_a: torch.Tensor,
        feat_a_t_dict: Dict[int, torch.Tensor],
    ):
        t_now = step_current_2hz - 1 + t
        n_step = t_now + 1

        if t == 0:
            hist_step = step_current_2hz
            batch_s = torch.cat(
                [
                    tokenized_agent["batch"] + tokenized_agent["num_graphs"] * t
                    for t in range(hist_step)
                ],
                dim=0,
            )
            batch_pl = torch.cat(
                [
                    map_feature["batch"] + tokenized_agent["num_graphs"] * t
                    for t in range(hist_step)
                ],
                dim=0,
            )
            inference_mask = pred_valid[:, :n_step]
            edge_index_t, r_t = self.build_temporal_edge(
                pos_a=pos_a,
                head_a=head_a,
                head_vector_a=head_vector_a,
                mask=pred_valid[:, :n_step],
            )
        else:
            hist_step = 1
            batch_s = tokenized_agent["batch"]
            batch_pl = map_feature["batch"]
            inference_mask = pred_valid[:, :n_step].clone()
            inference_mask[:, :-1] = False
            edge_index_t, r_t = self.build_temporal_edge(
                pos_a=pos_a,
                head_a=head_a,
                head_vector_a=head_vector_a,
                mask=pred_valid[:, :n_step],
                inference_mask=inference_mask,
            )
            edge_index_t[1] = (edge_index_t[1] + 1) // n_step - 1

        edge_index_pl2a, r_pl2a = self.build_map2agent_edge(
            pos_pl=map_feature["position"],
            orient_pl=map_feature["orientation"],
            pos_a=pos_a[:, -hist_step:],
            head_a=head_a[:, -hist_step:],
            head_vector_a=head_vector_a[:, -hist_step:],
            mask=inference_mask[:, -hist_step:],
            batch_s=batch_s,
            batch_pl=batch_pl,
        )
        edge_index_a2a, r_a2a = self.build_interaction_edge(
            pos_a=pos_a[:, -hist_step:],
            head_a=head_a[:, -hist_step:],
            head_vector_a=head_vector_a[:, -hist_step:],
            batch_s=batch_s,
            mask=inference_mask[:, -hist_step:],
        )

        for i in range(self.num_layers):
            _feat_temporal = feat_a if i == 0 else feat_a_t_dict[i]

            if t == 0:
                _feat_temporal = self.t_attn_layers[i](
                    _feat_temporal.flatten(0, 1), r_t, edge_index_t
                ).view(pos_a.shape[0], n_step, -1)
                _feat_temporal = _feat_temporal.transpose(0, 1).flatten(0, 1)

                _feat_map = (
                    map_feature["pt_token"]
                    .unsqueeze(0)
                    .expand(hist_step, -1, -1)
                    .flatten(0, 1)
                )

                _feat_temporal = self.pt2a_attn_layers[i](
                    (_feat_map, _feat_temporal), r_pl2a, edge_index_pl2a
                )
                _feat_temporal = self.a2a_attn_layers[i](
                    _feat_temporal, r_a2a, edge_index_a2a
                )
                _feat_temporal = _feat_temporal.view(n_step, pos_a.shape[0], -1).transpose(
                    0, 1
                )
                feat_a_now = _feat_temporal[:, -1]

                if i + 1 < self.num_layers:
                    feat_a_t_dict[i + 1] = _feat_temporal

            else:
                feat_a_now = self.t_attn_layers[i](
                    (_feat_temporal.flatten(0, 1), _feat_temporal[:, -1]),
                    r_t,
                    edge_index_t,
                )
                # * give same results as below, but more efficient
                # feat_a_now = self.t_attn_layers[i](
                #     _feat_temporal.flatten(0, 1), r_t, edge_index_t
                # ).view(n_agent, n_step, -1)[:, -1]

                feat_a_now = self.pt2a_attn_layers[i](
                    (map_feature["pt_token"], feat_a_now), r_pl2a, edge_index_pl2a
                )
                feat_a_now = self.a2a_attn_layers[i](
                    feat_a_now, r_a2a, edge_index_a2a
                )

                # [n_agent, n_step, hidden_dim]
                if i + 1 < self.num_layers:
                    # add newly inserted agent features (only when t changed)
                    n = feat_a_t_dict[i + 1].shape[0]
                    m = feat_a_now.shape[0]
                    if n!=m:
                        new_ag_his_fea_pad = torch.zeros(m-n, feat_a_t_dict[i + 1].shape[1], feat_a_t_dict[i + 1].shape[2], device=feat_a_t_dict[i + 1].device, dtype=feat_a_t_dict[i + 1].dtype)
                        feat_a_t_dict[i + 1] = torch.cat([feat_a_t_dict[i + 1], new_ag_his_fea_pad], dim=0)
                    # end add
                    feat_a_t_dict[i + 1] = torch.cat(
                        (feat_a_t_dict[i + 1], feat_a_now.unsqueeze(1)), dim=1
                    )

        next_token_logits = self.token_predict_head(feat_a_now)

        next_token_idx, next_token_traj_all = sample_next_token_traj(
            token_traj=tokenized_agent["token_traj"],
            token_traj_all=tokenized_agent["token_traj_all"],
            sampling_scheme=sampling_scheme,
            next_token_logits=next_token_logits,
            pos_now=pos_a[:, t_now],
            head_now=head_a[:, t_now],
            # pos_next_gt=tokenized_agent["gt_pos_raw"][:, n_step],
            # head_next_gt=tokenized_agent["gt_head_raw"][:, n_step],
            # valid_next_gt=tokenized_agent["gt_valid_raw"][:, n_step],
            pos_next_gt = None,
            head_next_gt = None,
            valid_next_gt = None,
            token_agent_shape=tokenized_agent["token_agent_shape"],
        )

        return (
            _feat_temporal,
            feat_a_now,
            next_token_logits,
            next_token_idx,
            next_token_traj_all,
            feat_a_t_dict,
        )

    def init_inference(
        self,
        tokenized_agent: Dict[str, torch.Tensor]
    ):
        n_agent = tokenized_agent["valid_mask"].shape[0]
        n_step_future_10hz = self.num_future_steps  # 80
        n_step_future_2hz = n_step_future_10hz // self.shift  # 16
        step_current_10hz = self.num_historical_steps - 1  # 10
        step_current_2hz = step_current_10hz // self.shift  # 2

        pos_a = tokenized_agent["gt_pos"][:, :step_current_2hz].clone()
        head_a = tokenized_agent["gt_heading"][:, :step_current_2hz].clone()
        head_vector_a = torch.stack([head_a.cos(), head_a.sin()], dim=-1)
        pred_idx = tokenized_agent["gt_idx"].clone()
        (
            feat_a,  # [n_agent, step_current_2hz, hidden_dim]
            agent_token_emb,  # [n_agent, step_current_2hz, hidden_dim]
            agent_token_emb_veh,  # [n_agent, hidden_dim]
            agent_token_emb_ped,  # [n_agent, hidden_dim]
            agent_token_emb_cyc,  # [n_agent, hidden_dim]
            veh_mask,  # [n_agent]
            ped_mask,  # [n_agent]
            cyc_mask,  # [n_agent]
            categorical_embs,  # List of len=2, shape [n_agent, hidden_dim]
        ) = self.agent_token_embedding(
            agent_token_index=tokenized_agent["gt_idx"][:, :step_current_2hz],
            trajectory_token_veh=tokenized_agent["trajectory_token_veh"],
            trajectory_token_ped=tokenized_agent["trajectory_token_ped"],
            trajectory_token_cyc=tokenized_agent["trajectory_token_cyc"],
            pos_a=pos_a,
            head_vector_a=head_vector_a,
            agent_type=tokenized_agent["type"],
            agent_shape=tokenized_agent["shape"],
            inference=True,
        )

        pred_traj_10hz = None
        pred_head_10hz = None
        if not self.training:
            pred_traj_10hz = torch.zeros(
                [n_agent, n_step_future_10hz, 2], dtype=pos_a.dtype, device=pos_a.device
            )
            pred_head_10hz = torch.zeros(
                [n_agent, n_step_future_10hz], dtype=pos_a.dtype, device=pos_a.device
            )

        # pred_valid = tokenized_agent["valid_mask"].clone()
        pred_valid = torch.zeros(
            (n_agent, step_current_2hz + n_step_future_2hz),
            dtype=torch.bool,
            device=pos_a.device,
        )
        pred_valid[:, :step_current_2hz] = tokenized_agent["valid_mask"][:, :step_current_2hz].clone()

        return (
            n_step_future_2hz,
            step_current_2hz,
            pos_a,
            head_a,
            head_vector_a,
            pred_idx,
            feat_a,
            agent_token_emb,
            agent_token_emb_veh,
            agent_token_emb_ped,
            agent_token_emb_cyc,
            veh_mask,
            ped_mask,
            cyc_mask,
            categorical_embs,
            pred_traj_10hz,
            pred_head_10hz,
            pred_valid,
        )

    def inference(
        self,
        tokenized_agent: Dict[str, torch.Tensor],
        map_feature: Dict[str, torch.Tensor],
        sampling_scheme: DictConfig,
    ) -> Dict[str, torch.Tensor]:
        (
            n_step_future_2hz,
            step_current_2hz,
            pos_a,
            head_a,
            head_vector_a,
            pred_idx,
            feat_a,
            agent_token_emb,
            agent_token_emb_veh,
            agent_token_emb_ped,
            agent_token_emb_cyc,
            veh_mask,
            ped_mask,
            cyc_mask,
            categorical_embs,
            pred_traj_10hz,
            pred_head_10hz,
            pred_valid,
        ) = self.init_inference(tokenized_agent)

        next_token_logits_list = []
        next_token_action_list = []
        feat_a_t_dict = {}
        for t in range(n_step_future_2hz):  # 0 -> 15
            (   _,
                _,
                next_token_logits,
                next_token_idx,
                next_token_traj_all,
                feat_a_t_dict,
            ) = self.inference_step(
                t=t,
                step_current_2hz=step_current_2hz,
                tokenized_agent=tokenized_agent,
                map_feature=map_feature,
                sampling_scheme=sampling_scheme,
                pos_a=pos_a,
                head_a=head_a,
                head_vector_a=head_vector_a,
                pred_valid=pred_valid,
                feat_a=feat_a,
                feat_a_t_dict=feat_a_t_dict,
            )

            (
                next_token_action,
                pos_a,
                head_a,
                head_vector_a,
                pred_valid,
                pred_idx,
            ) = update_agent_state(
                next_token_idx=next_token_idx,
                next_token_traj_all=next_token_traj_all,
                t=t,
                step_current_2hz=step_current_2hz,
                pos_a=pos_a,
                head_a=head_a,
                head_vector_a=head_vector_a,
                pred_valid=pred_valid,
                pred_idx=pred_idx,
                training=self.training,
                pred_traj_10hz=pred_traj_10hz,
                pred_head_10hz=pred_head_10hz,
            )

            feat_a, agent_token_emb = self.update_embedding(
                next_token_idx=next_token_idx,
                pos_a=pos_a,
                head_vector_a=head_vector_a,
                feat_a=feat_a,
                agent_token_emb=agent_token_emb,
                agent_token_emb_veh=agent_token_emb_veh,
                agent_token_emb_ped=agent_token_emb_ped,
                agent_token_emb_cyc=agent_token_emb_cyc,
                veh_mask=veh_mask,
                ped_mask=ped_mask,
                cyc_mask=cyc_mask,
                categorical_embs=categorical_embs,
            )

            next_token_logits_list.append(next_token_logits)  # [n_agent, n_token]
            next_token_action_list.append(next_token_action)

        out_dict = {
            # action that goes from [(10->15), ..., (85->90)]
            "next_token_logits": torch.stack(next_token_logits_list, dim=1),
            "next_token_valid": pred_valid[:, 1:-1],  # [n_agent, 16]
            # for step {5, 10, ..., 90} and act [(0->5), (5->10), ..., (85->90)]
            "pred_pos": pos_a,  # [n_agent, 18, 2]
            "pred_head": head_a,  # [n_agent, 18]
            "pred_valid": pred_valid,  # [n_agent, 18]
            "pred_idx": pred_idx,  # [n_agent, 18]
            # for step {5, 10, ..., 90}
            "gt_pos_raw": tokenized_agent["gt_pos_raw"],  # [n_agent, 18, 2]
            "gt_head_raw": tokenized_agent["gt_head_raw"],  # [n_agent, 18]
            "gt_valid_raw": tokenized_agent["gt_valid_raw"],  # [n_agent, 18]
            # or use the tokenized gt
            "gt_pos": tokenized_agent["gt_pos"],  # [n_agent, 18, 2]
            "gt_head": tokenized_agent["gt_heading"],  # [n_agent, 18]
            "gt_valid": tokenized_agent["valid_mask"],  # [n_agent, 18]
            # for shifting proxy targets by lr
            "next_token_action": torch.stack(next_token_action_list, dim=1),
        }

        if not self.training:  # 10hz predictions for wosac evaluation and submission
            out_dict["pred_traj_10hz"] = pred_traj_10hz
            out_dict["pred_head_10hz"] = pred_head_10hz
            pred_z = tokenized_agent["gt_z_raw"].unsqueeze(1)  # [n_agent, 1]
            out_dict["pred_z_10hz"] = pred_z.expand(-1, pred_traj_10hz.shape[1])

        return out_dict
