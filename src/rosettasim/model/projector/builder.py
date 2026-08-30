from torch import nn
import torch
from .MotionEmbeddingNet import SimpleMotionEmbeddingNet
from .smart_decoder import SMARTDecoder
from omegaconf import DictConfig
from src.smart.utils.weight_init import weight_init

class SMARTWrapper(nn.Module):
    def __init__(self, **kwargs) -> None:
        super(SMARTWrapper, self).__init__()
        self.encoder = SMARTDecoder(**kwargs)

    def forward(
        self, tokenized_map: dict, tokenized_agent: dict
    ) -> dict:
        return self.encoder(tokenized_map, tokenized_agent)

    def inference(
        self, tokenized_map: dict, tokenized_agent: dict, **kwargs
    ) -> dict:
        sampling_scheme = DictConfig({"criterium": "topk_prob", "num_k": 1, "temp": 1.0})
        return self.encoder.inference(tokenized_map, tokenized_agent, sampling_scheme=sampling_scheme, **kwargs)
class MLPLayer(nn.Module):

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int=None,
                 output_dim: int=None) -> None:
        super(MLPLayer, self).__init__()

        if hidden_dim is None:
            hidden_dim = output_dim

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.apply(weight_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)
def build_projector(config, projector_name_field, delay_load=False, **kwargs):
    assert projector_name_field in ['motion_projector', 'map_projector', 'motion_enc']
    projector_config = getattr(config, projector_name_field)
    llm_hidden_size = config.hidden_size
    if projector_name_field == 'motion_projector':
        projection_layer = nn.Identity()
        return nn.ModuleList([SimpleMotionEmbeddingNet(**projector_config).to(torch.float32), projection_layer.to(torch.float32)])
    elif projector_name_field == 'motion_enc':
        projection_layer = MLPLayer(projector_config.hidden_dim, llm_hidden_size, llm_hidden_size)
        enc = SMARTWrapper(**projector_config)
        pretrained_path = getattr(config, 'pretrain_enc', None)
        if pretrained_path is not None and not delay_load:
            print(f"Loading pretrained encoder from {pretrained_path}")
            state_dict = torch.load(pretrained_path, map_location='cpu', weights_only=False)
            enc.load_state_dict(state_dict['state_dict'], strict=False)
        return nn.ModuleList([enc.to(torch.float32), projection_layer.to(torch.float32)])
    elif projector_name_field == 'map_projector':
        projection_layer = nn.Linear(projector_config.hidden_dim, llm_hidden_size)
        map_id_emb = nn.Embedding(1961, llm_hidden_size)
        return nn.ModuleList([nn.Identity(), projection_layer.to(torch.float32), map_id_emb])
