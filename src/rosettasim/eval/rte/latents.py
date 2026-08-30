import os
import pickle
from argparse import ArgumentParser
from pathlib import Path

from src.rosettasim.third_party import require_scenario_dreamer

SCENARIO_DREAMER_ROOT = require_scenario_dreamer()

from scenario_dreamer.models.scenario_dreamer_autoencoder import ScenarioDreamerAutoEncoder
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
import torch
from torch.utils.data import Subset
from torch_geometric.data import Batch, HeteroData
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import BaseTransform

from src.rosettasim.eval.rte.preprocess import TokenProcessor
from src.rosettasim.utils import CONSOLE
from src.smart.datasets import MultiDataset
from rich.progress import track
from src.rosettasim.eval.rte.judge_data import policy_out2SD_in
# from scenario_dreamer.utils.viz import visualize_batch


class LegacyValidationTransform(BaseTransform):
    """Match the validation transform used by the former MultiDataModule."""

    def __call__(self, data) -> HeteroData:
        data = TokenProcessor._tokenize_map(data)
        return HeteroData(data)


def load_autoencoder(cfg_path=None, ckpt_path=None, device='cuda'):
    # loading autoencoder model here
    cfg_path = Path(cfg_path or SCENARIO_DREAMER_ROOT / 'cfgs').expanduser().resolve()
    if not cfg_path.is_dir():
        raise FileNotFoundError(f'ScenarioDreamer config directory not found: {cfg_path}')

    with initialize_config_dir(config_dir=str(cfg_path), version_base=None):
        cfg = compose(config_name="config")
    dataset_name = cfg.dataset_name.name
    if cfg.model_name == 'autoencoder':
        cfg = cfg.ae
        # not the cleanest solution, but need to track dataset name
        OmegaConf.set_struct(cfg, False)   # unlock to allow setting dataset name
        cfg.dataset_name = dataset_name
        OmegaConf.set_struct(cfg, True)    # relock

    model = ScenarioDreamerAutoEncoder.load_from_checkpoint(ckpt_path, cfg=cfg)
    model.eval()
    model.to(device)
    CONSOLE.log(f'Loaded autoencoder from checkpoint, model has {sum(p.numel() for p in model.parameters() if p.requires_grad)} trainable parameters.')
    return model
    
if __name__== '__main__':
    # ! only one GPU for now and the batch size is 1
    parser = ArgumentParser()
    parser.add_argument(
        '--val_raw_dir',
        type=str,
        default=os.environ.get(
            'RTE_VALIDATION_DATA_DIR', 'data/waymo_processed/validation'
        ),
        help='Directory containing preprocessed validation scenario pkl files.',
    )
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--save_path', type=str, default=os.environ.get(
        'PREPROCESSED_SD_LATENTS', 'data/waymo_processed/waymo_sd_latents'
    ),
                        help='Path to save the validation set embeddings.'
    )
    parser.add_argument('--devices', type=str, default='cuda')
    parser.add_argument('--scenario_id', type=str, default=None)
    parser.add_argument('--exclude_existed', action='store_true', help='Whether to exclude existed scenario ids in the save_path', default=True)
    # 7701158fe5475ff7
    args = parser.parse_args()
    # ! find the scenario that has been processed
    if args.exclude_existed:
        existing_files = os.listdir(args.save_path) if os.path.exists(args.save_path) else None
        existing_scenarios = [f.removesuffix('.pkl') for f in existing_files] if existing_files is not None and len(existing_files) > 0 else None
    else:
        existing_scenarios = None
    
    # ! setup validation dataset and model
    val_dataset = MultiDataset(
        raw_dir=args.val_raw_dir,
        transform=LegacyValidationTransform(),
    )
    excluded_scenarios = set(existing_scenarios or [])
    selected_indices = []
    for index, path in enumerate(val_dataset.raw_paths):
        scenario_path = Path(path)
        if not scenario_path.is_file() or scenario_path.suffix != '.pkl':
            continue
        if scenario_path.stem in excluded_scenarios:
            continue
        if args.scenario_id is not None and scenario_path.stem != args.scenario_id:
            continue
        selected_indices.append(index)

    if not selected_indices:
        raise RuntimeError(
            f'No validation scenarios matched in {args.val_raw_dir}. '
            'Check --scenario_id and --exclude_existed.'
        )

    val_dataset = Subset(val_dataset, selected_indices)
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.devices.startswith('cuda'),
        persistent_workers=args.num_workers > 0,
    )
    CONSOLE.log(f'Loaded {len(val_dataset)} validation scenarios from {args.val_raw_dir}')
    ckpt_path = os.getenv('SD_CKPT_PATH', None)
    if ckpt_path is None:
        raise RuntimeError('SD_CKPT_PATH environment variable is not set. Please set it to the path of the ScenarioDreamer autoencoder checkpoint.')
    # load model
    model = load_autoencoder(
        cfg_path=SCENARIO_DREAMER_ROOT / 'cfgs', ckpt_path=ckpt_path,
        device=args.devices)
    os.makedirs(args.save_path, exist_ok=True)
    CONSOLE.log(f'Saving valset latents to {args.save_path}')
    for i, data in track(enumerate(val_loader), total=len(val_loader)):
    # for i, data in enumerate(val_loader):
        try:
            current_time_index = 0
            agent_pos = data['agent']['position'][:, current_time_index:, :2]
            agent_heading = data['agent']['heading'][:, current_time_index:]
            av_indices = torch.where(data['agent']['role'][:, 0])[0]
            if av_indices.numel() != 1:
                raise ValueError(f'Expected one AV, found {av_indices.numel()}')

            batch = policy_out2SD_in(
                pred_pos=agent_pos,
                pred_heading=agent_heading,
                scenario_data=data,
                av_index=int(av_indices.item()),
                log_valid_mask=data['agent']['valid_mask'],
                pred_type=data['agent']['type'].clone(),
                normalize=True,
                cfg_dataset=model.cfg_dataset,
            )
            batch = Batch.from_data_list(batch)

            # visualize_batch(
            #     num_samples=1,
            #     agent_samples=batch['agent'].x,
            #     lane_samples=batch['lane'].x,
            #     agent_types = torch.argmax(batch['agent'].type, dim=1), #onehot to regular
            #     lane_types=None,
            #     lane_conn_samples=batch['lane', 'to', 'lane'].type, 
            #     data=batch,
            #     save_dir=os.path.join(args.save_path,'sd_valset_debug2'),
            #     epoch=2,
            #     batch_idx=data['scenario_id'][0],
            #     visualize_lane_graph=False
            # )

            batch = batch.to(args.devices)
            with torch.no_grad():
                agent_mu, lane_mu, agent_log_var, lane_log_var = model.model.forward_encoder(batch, return_lane_embeddings=False, return_stats=True)
                # agent_samples, lane_samples, agent_types, lane_types, lane_conn_samples, lane_cond_dis = model(batch)
            dis = dict( 
                agent_mu=agent_mu.cpu(),
                lane_mu=lane_mu.cpu(),
                agent_log_var=agent_log_var.cpu(),
                lane_log_var=lane_log_var.cpu(),
                scenario_id=data['scenario_id']
            )

        
            with open(os.path.join(args.save_path, f'{data["scenario_id"][0]}.pkl'), 'wb') as f:
                pickle.dump(dis, f)
        except Exception as e:
            CONSOLE.log(f'Error saving latent for {data["scenario_id"][0]}: {e}')
        # visualize to check
        # CONSOLE.log(f'Visualizing batch {i}')
        # visualize_batch(20, 
        #                 agent_samples, 
        #                 lane_samples, 
        #                 agent_types, 
        #                 lane_types, 
        #                 lane_conn_samples, 
        #                 batch, 
        #                 os.path.join(args.save_path, 'sd_reconstruct_check'),
        #                 1,
        #                 1)

        # CONSOLE.log(f'Finished visualizing batch {i}')
