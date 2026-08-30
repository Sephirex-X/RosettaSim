from typing import Dict, List, Optional

import torch
import torch.nn as nn
def _get_sinusoid_encoding_table(n_position, d_hid):
    ''' Sinusoid position encoding table '''

    # --- PyTorch Implementation ---

    # Create a tensor for position indices [0, 1, ..., n_position-1]
    # Shape: (n_position, 1)
    position = torch.arange(n_position).unsqueeze(1)

    # Create a tensor for the dimension indices [0, 1, ..., d_hid-1]
    # Shape: (d_hid,)
    # We only need the exponent part, so we calculate 2 * (hid_j // 2)
    # This results in [0, 0, 2, 2, 4, 4, ..., d_hid-2, d_hid-2] (if d_hid is even)
    div_term = torch.arange(d_hid)
    div_term = torch.pow(10000, (2 * (div_term // 2)) / d_hid)
    
    # Calculate the arguments for sin and cos
    # position * (1 / div_term) broadcasts to shape (n_position, d_hid)
    sinusoid_table = position / div_term

    # Apply sin to even indices (0, 2, 4, ...)
    sinusoid_table[:, 0::2] = torch.sin(sinusoid_table[:, 0::2])  # dim 2i

    # Apply cos to odd indices (1, 3, 5, ...)
    sinusoid_table[:, 1::2] = torch.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    # Add a batch dimension (1) at the beginning
    # Final shape: (1, n_position, d_hid)
    return sinusoid_table.unsqueeze(0)

class SimpleMotionEmbeddingNet(nn.Module):
    def __init__(self,
                 hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim    
        # self.type_a_emb = nn.Embedding(3, hidden_dim)
        # self.shape_emb = MLPLayer(3, hidden_dim, hidden_dim)
        self.action_queries = nn.Embedding(1, hidden_dim)
        self.action_queries.weight.data.fill_(0.0)
        # self.agent_num_emb = nn.Embedding(512, hidden_dim)

        # self.heading_emb = MLPLayer(2, hidden_dim, hidden_dim)
        # self.agent_pos_emb = MLPLayer(2, hidden_dim, hidden_dim)
        # self.vel_embeding = MLPLayer(2, hidden_dim, hidden_dim)

    def forward(        
        self,
        tokenized_agent: Dict[str, torch.Tensor],
        start_end: Optional[List[int]]=None
        ):
        agent_batch=tokenized_agent["batch"]
        # model_dtype = next(self.type_a_emb.parameters()).dtype

        pos_a = tokenized_agent["sampled_pos"]

        n_agent, n_step, traj_dim = pos_a.shape
        # rearrange agent_batch
        # agent_batch [0,0,0,1,1,2,2,2,2,...] -> agent_ids [0,1,2,0,1,0,1,2,3,...]
        batch_size = agent_batch.max().item() + 1
        agent_ids = agent_batch.clone()
        agent_ids_emb = torch.zeros((n_agent, self.hidden_dim), device=agent_batch.device)
        for b in range(batch_size):
            mask = agent_batch == b
            agent_ids[mask] = torch.arange(mask.sum(), device=agent_batch.device)
            agent_ids_emb[mask] = _get_sinusoid_encoding_table(mask.sum(), self.hidden_dim).to(agent_batch.device).unsqueeze(0)  # [1, n_agent_in_batch, hidden_dim]
        # action_token_emb = self.action_token_emb(agent_token_index) # [n_agent, n_step, hidden_dim]
        # agent_ids_emb = self.agent_num_emb(agent_ids).unsqueeze(1) # [n_agent, 1,hidden_dim]
        agent_ids_emb = agent_ids_emb.unsqueeze(1)  # [n_agent, 1, hidden_dim]
        feat_a = self.action_queries.weight.repeat(n_agent, n_step, 1)  # [n_agent, n_step, hidden_dim]
        return feat_a, agent_ids_emb  # [n_agent, n_step, hidden_dim]
