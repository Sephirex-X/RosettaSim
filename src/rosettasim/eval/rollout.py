import argparse
import os
# Set environment variables for logging
os.environ["LOGLEVEL"] = "INFO"
os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
# Must be set before CUDA is initialized by PyTorch.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import pickle
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm
from omegaconf import DictConfig

from src.rosettasim.utils import get_model_name_from_path
from src.rosettasim.model.builder import load_pretrained_model
from src.rosettasim.data.traffic import make_val_data_module
from src.smart.utils import transform_to_global, sample_next_token_traj
from src.utils.wosac_utils import get_scenario_id_int_tensor, get_scenario_rollouts
from src.utils.vis_waymo import VisWaymo
from src.utils import RankedLogger
from src.rosettasim.model.projector.agent_decoder_std import update_agent_state
from src.utils.wosac_utils import (
    get_first_rollout_for_visualization,
    get_scenario_long_term_rollouts,
)
from src.rosettasim.eval.visualization import plot_val
from src.rosettasim.model.traffic_arch import insert_state_idx, remove_state_idx, AG_SHAPE, SNAP_DIST_THRESHOLD
from src.rosettasim.model.projector.MotionEmbeddingNet import _get_sinusoid_encoding_table
from src.rosettasim.utils import CONSOLE
from src.rosettasim.eval.config import distributed_indices, load_eval_config
from src.rosettasim.eval.reproducibility import (
    configure_deterministic,
    resolve_seed,
    seed_everything,
)
#  export TF_USE_LEGACY_KERAS=1 remember this for tensorflow 2.0 compatibility
log = RankedLogger(__name__, rank_zero_only=True)
hard_code_index = [132, 135, 137, 1418, 1937, 1785, 535, 2041, 930, 1067, 1839, 1844, 825, 1731, 1224, 1617, 1882, 1116, 2022, 617, 875, 1017, 244, 1273, 1787, 1660, 1021] # abnormal token idx, doesn't effect the final performance but visually looks weird. e.g. teleporting.
def parse_args():
    """
    Parse command line arguments.
    """
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=str, default=None)
    config_args, _ = config_parser.parse_known_args()
    eval_cfg = load_eval_config(config_args.config) if config_args.config else None
    model_cfg = eval_cfg.model if eval_cfg is not None else None
    data_cfg = eval_cfg.data if eval_cfg is not None else None
    infer_cfg = model_cfg.infer if model_cfg is not None else None

    parser = argparse.ArgumentParser(description="Evaluate Traffic LLM in Closed Loop")
    parser.add_argument("--config", type=str, default=config_args.config)

    # Model arguments
    parser.add_argument("--model_path", type=str, default=model_cfg.checkpoint if model_cfg else "ckpts/rosettasim-qwen-0.5b", help="Path to the model checkpoint")
    parser.add_argument("--model_name", type=str, default=model_cfg.name if model_cfg else "rosettasim", help="Evaluation model adapter")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use for computation")
    parser.add_argument("--seed_agent", action="store_true", default=eval_cfg.insert_agents if eval_cfg else False, help="Whether to insert & remove agent")
    parser.add_argument("--use_flash_attn", action="store_true", default=model_cfg.get("use_flash_attn", False) if model_cfg else False, help="Whether to use flash attention")

    # Data arguments
    parser.add_argument("--val_raw_dir", type=str, default=data_cfg.val_raw_dir if data_cfg else "data/waymo_processed/validation", help="Path to validation data")
    parser.add_argument("--tf_record_dir", type=str, default=data_cfg.tf_record_dir if data_cfg else "data/waymo_processed/validation_tfrecords_splitted", help="Path to tfrecords for validation")
    parser.add_argument("--train_raw_dir", type=str, default=data_cfg.get("train_raw_dir", "") if data_cfg else '', help="Path to training data (for debug)")
    parser.add_argument("--train_max_num", type=int, default=data_cfg.get("train_max_num", 128) if data_cfg else 128, help="Max number of training samples")
    parser.add_argument("--num_workers", type=int, default=eval_cfg.backend.get("dataloader_workers", 2) if eval_cfg else 2, help="Number of DataLoader workers")
    parser.add_argument("--batch_size", type=int, default=infer_cfg.get("batch_size", 1) if infer_cfg else 1, help="Inference batch size for model adapters that support batched scenes")
    # Simulation arguments
    parser.add_argument("--num_k", type=int, default=infer_cfg.get("top_k", 1) if infer_cfg else 1, help="Number of K for sampling (NUM_K)")
    parser.add_argument("--topp", type=float, default=infer_cfg.get("topp", 0.95) if infer_cfg else 0.95, help="Top-p sampling value (TOP_P)")
    parser.add_argument("--criterium", type=str, default=infer_cfg.get("criterion", "topk_prob") if infer_cfg else "topk_prob", help="Sampling criterium (CRITERIUM), should be 'topk_prob' or 'nucleus'")
    parser.add_argument("--num_rollout", type=int, default=eval_cfg.num_rollouts if eval_cfg else 1, help="Number of rollouts per scenario (NUM_ROLLOUT)")
    parser.add_argument("--enc_gt", action="store_true", default=model_cfg.get("enc_gt", False) if model_cfg else False, help="Use ground truth encoding (ENC_GT)")
    parser.add_argument("--sim_step", type=int, default=eval_cfg.future_steps if eval_cfg else 80, help="Number of future simulation steps (SIM_STEP)")
    parser.add_argument("--seed_temp", type=float, default=infer_cfg.get("insert_agent_type_temperature", 1.0) if infer_cfg else 1.0, help="Temperature for inserted-agent type sampling")
    parser.add_argument("--temperature", type=float, default=infer_cfg.get("temperature", 1.0) if infer_cfg else 1.0, help="Model token sampling temperature")
    # Output arguments
    parser.add_argument("--num_eval_samples", type=int, default=eval_cfg.num_eval_samples if eval_cfg else 880, help="Global number of evaluation samples, -1 means eval all samples")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output/eval/legacy",
        help="Directory to save results",
    )
    parser.add_argument("--verbose", action="store_true", default=model_cfg.get("verbose", False) if model_cfg else False, help="Enable verbose logging")
    parser.add_argument("--visualize", action="store_true", default=model_cfg.get("visualize", False) if model_cfg else False, help="Enable visualization")
    parser.add_argument("--cache_dir", type=str, default=None, help="Directory to cache rollouts")
    # Multi-process
    parser.add_argument("--rank", type=int, default=0, help="Process rank (shard id)")
    parser.add_argument("--world_size", type=int, default=1, help="Total number of processes")
    parser.add_argument("--dist_dump_dir", type=str, default=None, help="If set, dump metrics to this dir instead of computing final result")
    parser.add_argument(
        "--seed",
        type=str,
        default=eval_cfg.seed if eval_cfg else None,
        help="Seed integer, or the explicit value 'random'.",
    )
    return parser.parse_args()

def run_closed_loop_simulation(batch, model, args):
    """
    Run closed-loop simulation for a batch.
    
    Args:
        batch: The data batch.
        model: The loaded model.
        args: Parsed arguments.
        
    Returns:
        Dictionary containing predicted trajectories, headings, z-coordinates, and validation masks.
    """
    n_step_future_10hz = args.sim_step
    model.update_future_steps(n_step_future_10hz)

    n_step_future_2hz = n_step_future_10hz // 5  # 16
    step_current_10hz = 11 - 1  # 10
    step_current_2hz = step_current_10hz // 5  # 2

    # Crop tokenized agent first
    tokenized_agent = batch.tokenized_agent.copy()
    # Initialize prediction tensors
    pos_a = tokenized_agent['sampled_pos']  # (n_agent, n_step, 2)
    n_agent, _, _ = pos_a.shape
    ori_ag_num = n_agent
    pred_traj_10hz = torch.zeros(
        [n_agent, n_step_future_10hz, 2], dtype=pos_a.dtype, device=pos_a.device
    )
    pred_head_10hz = torch.zeros(
        [n_agent, n_step_future_10hz], dtype=pos_a.dtype, device=pos_a.device
    )
    pred_state_2hz = torch.zeros(
        [n_agent, n_step_future_2hz+step_current_2hz], dtype=pos_a.dtype, device=pos_a.device
    )
    if args.verbose:
        print("Closed-loop simulation")
    feat_a_t_dict = {}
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
    ) = model.init_enc_inference(tokenized_agent)
    use_map = model.use_map_token()
    map_feature = model.get_map_feature_from_motion_enc(batch.tokenized_map)
    model.register_sp_token_emb(device=tokenized_agent['sampled_idx'].device)
    feat_a_t_dict = {}
    sampling_scheme = DictConfig({"criterium": args.criterium, "num_k": args.num_k, "temp": args.temperature, "top_p": args.topp})
    if use_map:
        map_feature_ = model.get_map_feature(batch.tokenized_map)  # [n_map, hidden_size]
        map_feature_ = model.project_map_feature_to_llm_dim(map_feature_)
    pred_state_2hz[:, 0:step_current_2hz] = pred_valid[:, 0:step_current_2hz].clone()

    inserted_agent_shape_list = []
    inserted_agent_type_list = []
    num_insert = 0
    # Simulate time loop
    for step in (
        pbar := tqdm(range(n_step_future_2hz), leave=False, desc='Timestep ...', disable=(args.rank != 0))
    ):
        n_agent, n_step, _ = pos_a.shape
        current_step_2hz = step_current_2hz + step
        (   _feat_temporal,
            feat_a_now, #A, D
            next_token_logits_ori,
            _,
            next_token_traj_all,
            feat_a_t_dict,
        ) = model.enc_inference_step(
            t=step,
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
        mask_ = pred_valid[:, current_step_2hz-1:current_step_2hz].bool()
        agent_attention_mask_ = mask_  

        agent_batch = tokenized_agent["batch"]
        assert agent_batch.max().item() == 0, "Currently only support batch_size=1 for closed-loop eval."
        agent_ids = torch.arange(n_agent, device=pos_a.device)
        
        # agent_ids_emb = model.get_motion_embedding_net().agent_num_emb(agent_ids).unsqueeze(1)
        agent_ids_emb = _get_sinusoid_encoding_table(n_agent, model.get_motion_embedding_net().hidden_dim).squeeze(0).to(pos_a.device)  # [n_agent, hidden_dim]
        agent_ids_emb = agent_ids_emb.unsqueeze(1)  # [n_agent, 1, hidden_dim]
        motion_enc_feat_a = model.project_motion_enc_feature_to_llm_dim(feat_a_now.unsqueeze(1).clone())
        motion_enc_feat_a += agent_ids_emb
        n_agent, n_step, _ = motion_enc_feat_a.shape

        action_queries = model.get_motion_embedding_net().action_queries.weight.repeat(n_agent, n_step, 1)
        action_queries += agent_ids_emb
        feat_a_ = action_queries
        


        if use_map:
            # fov on map
            dist_threshold = 75 # meters
            map_pos = batch.tokenized_map['position']  # [n_map, 2]
            map_head = batch.tokenized_map['orientation']  # [n_map]
            road_type = batch.tokenized_map['pl_type'] # [n_map]

        inputs_embeds = torch.cat([motion_enc_feat_a[mask_], feat_a_[mask_]], dim=0).unsqueeze(1)
        n_validate_seq_agent = mask_.sum().item()
        attention_mask = torch.ones(inputs_embeds.shape[:-1], device=inputs_embeds.device).long().transpose(0, 1)

        inputs_embeds = inputs_embeds.transpose(0, 1)  # [n_step, n_agent_b+2, hidden_size]
 
        
        # attention_mask = torch.ones(inputs_embeds.shape[:-1], device=inputs_embeds.device).long()
        if model.get_model().dtype == torch.bfloat16:
            inputs_embeds = inputs_embeds.to(torch.bfloat16)
        model_input = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "use_cache": args.seed_agent,
            "inference": True,
            # "output_attentions": True,
        }

        model_output = model(**model_input)
        logist = model_output.logits_motion  # (bs, seq_len, vocab_size)
        if model.get_model().dtype == torch.bfloat16:
            logist = logist.to(torch.float32)
        # logist = logist[:, -n_agent-1:-1, :2048]
        logist = logist[:, -n_validate_seq_agent-1:-1, :2048]
        # logist[...,0] = float('-inf')  # mask the PAD token
        logist_template = next_token_logits_ori.clone()
        logist_template[mask_[:,0]] = logist
        logist = logist_template.unsqueeze(0)

        t_now = step_current_2hz - 1 + step
        n_step = t_now + 1

        insert_mask = torch.zeros_like(mask_[:,0]).bool()
        insert_mask[n_agent - num_insert:] = True if num_insert >0 else False

        # valid_mask = tokenized_agent['valid_mask'][:, t_now+1]
        next_token_idx, next_token_traj_all = sample_next_token_traj(
            token_traj=tokenized_agent["token_traj"],
            token_traj_all=tokenized_agent["token_traj_all"],
            sampling_scheme=sampling_scheme,
            next_token_logits=next_token_logits_ori if args.enc_gt else logist[0],
            pos_now=pos_a[:, t_now],
            head_now=head_a[:, t_now],
            # pos_next_gt=tokenized_agent["gt_pos_raw"][:, n_step],
            # head_next_gt=tokenized_agent["gt_head_raw"][:, n_step],
            # valid_next_gt=tokenized_agent["gt_valid_raw"][:, n_step],
            pos_next_gt=None,
            head_next_gt=None,
            valid_next_gt=None,
            token_agent_shape=tokenized_agent["token_agent_shape"],
            insert_mask=insert_mask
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
            t=step,
            step_current_2hz=step_current_2hz,
            pos_a=pos_a,
            head_a=head_a,
            head_vector_a=head_vector_a,
            pred_valid=pred_valid,
            pred_idx=None,
            training=False,
            pred_traj_10hz=pred_traj_10hz,
            pred_head_10hz=pred_head_10hz,
        )
        
        

        if args.seed_agent and (current_step_2hz < n_step_future_2hz -1):
            model.update_current_collision_info(pos_a, head_a, pred_valid, current_step_2hz)

            pos_cur = pos_a[:, current_step_2hz]  # (n_agent, 2)
            heading_cur = head_a[:, current_step_2hz]  # (n_agent, )
            index_map, _ = model.get_model().grid_tokenizer.encode_pos(x=pos_cur, y=pos_cur[0:1], theta_y=torch.pi/2+heading_cur[0:1]) # (n_agent, )
            
            rel_ag_heading = heading_cur - heading_cur[0:1]  # (n_agent, )
            index_rel_heading_map = model.get_model().grid_tokenizer.encode_heading(rel_ag_heading)  # (n_agent, )
            grid_heading_emb = model.get_model().occ_heading_embedding(index_rel_heading_map).unsqueeze(1)  # (n_agent, hidden_size)

            cur_grid_pos = model.get_model().grid_tokenizer.grid[index_map].to(model.get_model().dtype)  # (n_agent, 2)
            grid_feature_embedding = model.get_model().occ_embedding(cur_grid_pos).unsqueeze(1)  # (n_agent, 1, hidden_size)
            grid_id_embedding = model.get_map_id_embedding(index_map).unsqueeze(1)  # (n_agent, 1,hidden_size)
            grid_feature_embedding += grid_id_embedding + agent_ids_emb + grid_heading_emb  # (n_agent, 1, hidden_size)

            ag_pos_rel = pos_a - pos_a[0:1]  # (n_agent_b, 18, 2)
            ag_pos_rel_dist = torch.norm(ag_pos_rel, dim=-1)  # (n_agent_b, 18)
            grid_dist_mask = ag_pos_rel_dist < dist_threshold  # (n_agent_b, 18)
            grid_dist_mask = grid_dist_mask[:, -1:] 
            grid_attn_mask = agent_attention_mask_ & grid_dist_mask  # (n_agent_b, n_step-1)
            map_pos_rel = map_pos - pos_cur[0:1]
            map_pos_rel_dist = torch.norm(map_pos_rel, dim=-1)  # (npl,)
            type_mask = road_type ==0
            from ops.nms import nms_cpp
            nms_mask = nms_cpp.nms_2d(map_pos.cpu(), 3.0).to(map_pos.device)  # (npl, )
            type_nms_mask = (type_mask & nms_mask) # (npl,)
            fov_mask = (map_pos_rel_dist < dist_threshold)
            final_map_mask = fov_mask & type_nms_mask
            map_feature_fov = map_feature_[final_map_mask] # (n_map_fov, hidden_size)
            map_pos_fov = map_pos[final_map_mask]
            map_heading_fov = map_head[final_map_mask]
            index_map_grid, _ = model.get_model().grid_tokenizer.encode_pos(x=map_pos_fov, y=pos_cur[0:1], theta_y=torch.pi/2+heading_cur[0:1]) # (n_map_fov, )
            map_id_emb = model.get_map_id_embedding(index_map_grid).unsqueeze(1)
            map_heading_rel = model.get_model().grid_tokenizer.encode_heading(map_heading_fov-heading_cur[0:1])  # (1, )
            map_heading_emb = model.get_model().occ_heading_embedding(map_heading_rel).unsqueeze(1)  # (1, hidden_size)
            map_feature_fov = map_feature_fov.unsqueeze(1) + map_id_emb + map_heading_emb  # [n_map_fov, 1, hidden_size]
            map_attn_mask = torch.ones(map_feature_fov.shape[0], device=map_feature_fov.device).bool().unsqueeze(0)  # [1, n_map_fov]
            generated_ids, remove_ag_ids, insert_ag_closet_ids, new_type, new_heading = model.manual_generate_efficient(
                output=model_output,
                attention_mask=attention_mask,
                insert_embedding=torch.concat([map_feature_fov, grid_feature_embedding], dim=0),
                insert_mask = torch.concat([map_attn_mask, grid_attn_mask.transpose(0,1)], dim=1),
                seed_temp=args.seed_temp,

            )
            vis_remove_ids = []

            remove_ag_ids = []
            # get the index where next_token_idx==hard_code_index_tensor and those index shoud add into vis_remove_ids as well;
            for agent_ids, motion_token_idx in enumerate(next_token_idx):
                if motion_token_idx.item() in hard_code_index and agent_ids!=0: 
                    remove_ag_ids.append(agent_ids)
            remove_ag_ids = torch.tensor(remove_ag_ids, device=pos_a.device)
            next_pos = pos_a[:, n_step]  # (n_agent, 2)
            dists_from_ego = torch.norm(next_pos - next_pos[0:1], dim=-1)  # (n_agent, )
            remove_ag_ids_heuristic = (dists_from_ego > dist_threshold).nonzero(as_tuple=False).squeeze(-1)  # (n_remove, )
            remove_ag_ids = torch.unique(torch.cat([remove_ag_ids, remove_ag_ids_heuristic], dim=0).long())
            for remove_id in remove_ag_ids:
                if (remove_id < n_agent) and pred_valid[remove_id, t_now] == True:
                    pred_state_2hz[remove_id, n_step-1] = remove_state_idx
                    vis_remove_ids.append(remove_id.item())

            preception_dist_threshold = 150  # meters
            invalidate_prediction_mask = (dists_from_ego > preception_dist_threshold).nonzero(as_tuple=False).squeeze(-1)  # (n_remove, )
            pred_valid[invalidate_prediction_mask, n_step:] = 0

            num_insert = len(insert_ag_closet_ids)
            if args.verbose:
                print(f"Insert agents at {insert_ag_closet_ids} at step {current_step_2hz}")
            
            #     pred_heading = model.get_model().grid_tokenizer.decode_heading(heading) 
            # num_insert = 0
            

            if num_insert > 0:
                # get newly inserted agent pos & head
                # seed_agent_map_id = map_ids_mapping[insert_ag_closet_ids]

                insert_agent_pos_local = model.get_model().grid_tokenizer.grid[insert_ag_closet_ids]  # (n_insert, 2)
                insert_agent_global, _ = transform_to_global(
                    insert_agent_pos_local.unsqueeze(1), # (n_insert, 1, 2)
                    torch.zeros_like(insert_agent_pos_local[:,0].unsqueeze(1)), # (n_insert, 1)
                    pos_a[0:1, n_step].repeat(num_insert,1), # (n_insert, 2)
                    head_a[0:1, n_step].repeat(num_insert), # (n_insert, )
                )  # (n_insert, 1, 2)
                insert_agent_global = insert_agent_global.squeeze(1)  # (n_insert, 2)
                new_heading_index = new_heading
                pred_heading = model.get_model().grid_tokenizer.decode_heading(new_heading_index)  # (n_insert, )
                pred_heading += head_a[0:1, n_step].repeat(num_insert)
                dists = torch.cdist(insert_agent_global, map_pos[type_mask]) # (n_insert, n_map_fov)
                closest_map_idx = torch.argmin(dists, dim=-1)  # (n_insert, )
                valid_closest_mask = torch.min(dists, dim=-1).values < SNAP_DIST_THRESHOLD  # (n_insert, )
                insert_agent_global[valid_closest_mask] = map_pos[type_mask][closest_map_idx[valid_closest_mask]]
                heading_diff = torch.abs(pred_heading - map_head[type_mask][closest_map_idx])  # (n_insert, )
                big_heading_diff_mask = heading_diff >= torch.pi/3 # 60 degrees
                valid_closest_mask = valid_closest_mask & big_heading_diff_mask
                pred_heading[valid_closest_mask] = map_head[type_mask][closest_map_idx[valid_closest_mask]]

                insert_agent_head = pred_heading  # (n_insert, )


                insert_agent_pos = insert_agent_global  # (n_insert, 2)
                insert_agent_type = new_type
                init_motion_token_idx = torch.ones_like(insert_agent_type).long() * -1 # (n_insert, ) suppose the init motion token is 1 for now
                agent_shape = torch.tensor(AG_SHAPE, device=pos_a.device)
                insert_agent_shape = agent_shape[insert_agent_type]  # (n_insert, 3)
                # update spatially
                inserted_agent_shape_list.append(insert_agent_shape)
                inserted_agent_type_list.append(insert_agent_type)
                # insert the new agent into the tensors
                next_token_idx = torch.cat([next_token_idx, init_motion_token_idx], dim=0) # (n_agent + n_insert, )

                pos_a_new = torch.zeros(n_agent + num_insert, pos_a.shape[1], pos_a.shape[2], device=pos_a.device)
                pos_a_new[:n_agent] = pos_a
                pos_a_new[n_agent:, n_step] = insert_agent_pos
                pos_a = pos_a_new

                head_a_new = torch.zeros(n_agent + num_insert, head_a.shape[1], device=head_a.device)
                head_a_new[:n_agent] = head_a
                head_a_new[n_agent:, n_step] = insert_agent_head
                head_a = head_a_new

                head_vector_a_new = torch.zeros(n_agent + num_insert, head_vector_a.shape[1], head_vector_a.shape[2], device=head_vector_a.device)
                head_vector_a_new[:n_agent] = head_vector_a
                head_vector_a_new[n_agent:, n_step] = torch.stack([
                    torch.cos(insert_agent_head), torch.sin(insert_agent_head)
                ], dim=-1)
                head_vector_a = head_vector_a_new

                feat_a_new = torch.zeros(n_agent + num_insert, feat_a.shape[1], feat_a.shape[2], device=feat_a.device)
                feat_a_new[:n_agent] = feat_a
                feat_a = feat_a_new

                agent_token_emb_new = torch.zeros(n_agent + num_insert, agent_token_emb.shape[1], agent_token_emb.shape[2], device=agent_token_emb.device)
                agent_token_emb_new[:n_agent] = agent_token_emb
                agent_token_emb = agent_token_emb_new

                veh_mask_new = torch.zeros(n_agent + num_insert, device=veh_mask.device).bool()
                veh_mask_new[:n_agent] = veh_mask
                veh_mask_new[n_agent:] = (insert_agent_type == 0)
                veh_mask = veh_mask_new

                ped_mask_new = torch.zeros(n_agent + num_insert, device=ped_mask.device).bool()
                ped_mask_new[:n_agent] = ped_mask
                ped_mask_new[n_agent:] = (insert_agent_type == 1)
                ped_mask = ped_mask_new

                cyc_mask_new = torch.zeros(n_agent + num_insert, device=cyc_mask.device).bool()
                cyc_mask_new[:n_agent] = cyc_mask
                cyc_mask_new[n_agent:] = (insert_agent_type == 2)
                cyc_mask = cyc_mask_new

                categorical_embs_new_0 = model.get_model().motion_enc[0].encoder.agent_encoder.type_a_emb(insert_agent_type) # (n_insert, cat_emb_dim)
                categorical_embs_new_1 = model.get_model().motion_enc[0].encoder.agent_encoder.shape_emb(insert_agent_shape) # (n_insert, cat_emb_dim)
                categorical_embs = [
                    torch.cat([categorical_embs[0], categorical_embs_new_0], dim=0),
                    torch.cat([categorical_embs[1], categorical_embs_new_1], dim=0),
                ]
                pred_valid_new = torch.zeros(n_agent + num_insert, pred_valid.shape[1], device=pred_valid.device)
                pred_valid_new[:n_agent] = pred_valid
                pred_valid_new[n_agent:, n_step] = 1  # assume the inserted agent is valid from the next step
                pred_valid = pred_valid_new.bool()

                pred_traj_10hz_new = torch.zeros(n_agent + num_insert, pred_traj_10hz.shape[1], pred_traj_10hz.shape[2], device=pred_traj_10hz.device)
                pred_traj_10hz_new[:n_agent] = pred_traj_10hz
                pred_traj_10hz = pred_traj_10hz_new
                
                pred_head_10hz_new = torch.zeros(n_agent + num_insert, pred_head_10hz.shape[1], device=pred_head_10hz.device)
                pred_head_10hz_new[:n_agent] = pred_head_10hz
                pred_head_10hz = pred_head_10hz_new

                pred_state_2hz_new = torch.zeros(n_agent + num_insert, pred_state_2hz.shape[1], device=pred_state_2hz.device)
                pred_state_2hz_new[:n_agent] = pred_state_2hz
                pred_state_2hz_new[n_agent:, n_step] = insert_state_idx
                pred_state_2hz = pred_state_2hz_new
                
                # this used in motion enc
                tokenized_agent["batch"] = torch.zeros(n_agent + num_insert, device=tokenized_agent["batch"].device).long() 
                # this used in func. 'sample_next_token_traj'
                ori_token_traj_all_ = tokenized_agent["token_traj_all"].clone()
                token_traj_all_type_cat = torch.stack([tokenized_agent['agent_token_all_veh'], tokenized_agent['agent_token_all_ped'], tokenized_agent['agent_token_all_cyc']], dim=0) # (0: veh, 1: ped, 2: cyc) (3, 2048, 6, 4, 2)
                new_token_traj_all = token_traj_all_type_cat[insert_agent_type]  # (n_insert, 6, 4, 2)
                tokenized_agent["token_traj_all"]  = torch.cat([ori_token_traj_all_, new_token_traj_all], dim=0)  # (n_agent + n_insert, 2048, 6, 4, 2)

                ori_token_traj_ = tokenized_agent["token_traj"].clone()
                token_traj_type_cat = torch.stack([tokenized_agent['trajectory_token_veh'], tokenized_agent['trajectory_token_ped'], tokenized_agent['trajectory_token_cyc']], dim=0) # (0: veh, 1: ped, 2: cyc) (3, 2048, 8)
                new_token_traj = token_traj_type_cat[insert_agent_type].reshape(num_insert, 2048, 4, 2)  # (n_insert, 2048 ,8)-->(n_insert, 2048, 4, 2)
                tokenized_agent["token_traj"]  = torch.cat([ori_token_traj_, new_token_traj], dim=0)  # (n_agent + n_insert, 2048, 4, 2)
                # update agent type
                new_agent_type = torch.ones(n_agent + num_insert, device=tokenized_agent["type"].device).long()*-1
                new_agent_type[n_agent:] = insert_agent_type
        if args.verbose:
            print(f"Step {step+1}/{n_step_future_2hz}, Next token indices: {next_token_idx}")
        # update temporal embedding
        feat_a, agent_token_emb = model.update_enc_embedding(
            next_token_idx=next_token_idx,                          # (n_agent, )
            pos_a=pos_a,                                            # (n_agent, n_step+1, 2)
            head_vector_a=head_vector_a,                            # (n_agent, n_step+1, 2)
            feat_a=feat_a,                                          # (n_agent, n_step, hidden_size)
            agent_token_emb=agent_token_emb,                        # (n_agent, n_step, hidden_size)
            agent_token_emb_veh=agent_token_emb_veh,                # (2048, max_num_agent_token, hidden_size)
            agent_token_emb_ped=agent_token_emb_ped,                # (2048, max_num_agent_token, hidden_size)
            agent_token_emb_cyc=agent_token_emb_cyc,                # (2048, max_num_agent_token, hidden_size)
            veh_mask=veh_mask,                                      # (n_agent, )
            ped_mask=ped_mask,                                      # (n_agent, )
            cyc_mask=cyc_mask,                                      # (n_agent, )
            categorical_embs=categorical_embs,                      # 0: ( n_agent, cat_emb_dim) 1: ( n_agent, cat_emb_dim)
            agent_type=new_agent_type if num_insert >0 else None,   # (n_agent, )
        ) # feat_a: (n_agent, n_step+1, hidden_size), agent_token_emb: (n_agent, n_step+1, hidden_size)
        allocated_memory = torch.cuda.memory_allocated() / (1024 ** 3)
        pbar.set_postfix(memory=f'{allocated_memory:.2f}GB',
                        insert=f'{num_insert}/{n_agent-ori_ag_num}',)

    torch.cuda.empty_cache()

    pred_z_10hz = torch.zeros(
        [n_agent, n_step_future_10hz], dtype=pos_a.dtype, device=pos_a.device
    )
    if not args.seed_agent:
        pred_z_10hz = tokenized_agent["gt_z_raw"].unsqueeze(-1).repeat(1, n_step_future_10hz)
    # pred_valid is in 2Hz, we need to upsample it to 10Hz
    # need to check if the following is fit with 'update_agent_state' func.
    validate_mask_10hz = torch.zeros(
        [n_agent, n_step_future_10hz], dtype=pos_a.dtype, device=pos_a.device
    )
    pred_state_10hz = torch.zeros(
        [n_agent, n_step_future_10hz], dtype=pos_a.dtype, device=pos_a.device
    )

    insert_mask = pred_state_2hz == insert_state_idx
    remove_mask = pred_state_2hz == remove_state_idx

    pred_state_2hz = pred_valid.clone().long()
    # before insert is 0, after is 1
    # after remove is 0
    insert_time_index = insert_mask.float().argmax(dim=1)  # (n_agent, )
    remove_time_index = remove_mask.float().argmax(dim=1)  # (n_agent, )
    flip_mask = torch.zeros_like(pred_state_2hz).bool()
    flip_mask[torch.arange(n_agent, device=pos_a.device), remove_time_index] = True
    remove_mask = flip_mask
    before_insert_mask = torch.arange(pred_state_2hz.shape[1], device=pos_a.device).unsqueeze(0).repeat(n_agent,1) < insert_time_index.unsqueeze(1)  # (n_agent, n_step)
    after_insert_mask = ~before_insert_mask & (insert_time_index.unsqueeze(1) != 0)
    before_remove_mask = torch.arange(pred_state_2hz.shape[1], device=pos_a.device).unsqueeze(0).repeat(n_agent,1) < remove_time_index.unsqueeze(1)  # (n_agent, n_step)
    after_remove_mask = ~before_remove_mask & (remove_time_index.unsqueeze(1) !=0)
    pred_state_2hz[before_insert_mask] = 0
    pred_state_2hz[after_insert_mask] = 1
    pred_state_2hz[before_remove_mask] = pred_state_2hz[before_remove_mask]
    pred_state_2hz[after_remove_mask] = 0
    pred_state_2hz[insert_mask] = insert_state_idx # (N, T)
    pred_state_2hz[remove_mask] = remove_state_idx

    pred_valid = pred_valid[:, step_current_2hz:]
    pred_state_2hz = pred_state_2hz[:, step_current_2hz:]
    # modify pred_valid for metric calculation
    pred_valid = pred_state_2hz.bool()
    for i in range(n_step_future_2hz):
        validate_mask_10hz[:, i*5:(i+1)*5] = pred_valid[:, i:i+1]
        pred_state_10hz[:, i*5:(i+1)*5] = pred_state_2hz[:, i:i+1]

    pred_ag_shape = torch.zeros(n_agent, 3, device=pos_a.device)
    pred_ag_shape[:ori_ag_num] = batch.tokenized_agent['shape']
    pred_ag_type = torch.zeros(n_agent, dtype=torch.long, device=pos_a.device)
    pred_ag_type[:ori_ag_num] = batch.tokenized_agent['type']

    
    if len(inserted_agent_shape_list) >0:
        inserted_agent_shapes = torch.cat(inserted_agent_shape_list, dim=0)
        pred_ag_shape[ori_ag_num:] = inserted_agent_shapes
    if len(inserted_agent_type_list) >0:
        inserted_agent_types = torch.cat(inserted_agent_type_list, dim=0)
        pred_ag_type[ori_ag_num:] = inserted_agent_types

    return {'pred_traj_10hz': pred_traj_10hz.float(), 
            'pred_head_10hz': pred_head_10hz.float(), 
            'pred_z_10hz': pred_z_10hz.float(), 
            'validate_mask_10hz': validate_mask_10hz,
            'pred_state_10hz': pred_state_10hz,
            'pred_state_2hz': pred_state_2hz,
            'pred_ag_shape': pred_ag_shape,
            'pred_ag_type': pred_ag_type,
            'pred_traj_2hz': pos_a, # (n_agent, n_step_future_2hz+2, 2)
            'pred_head_2hz': head_a}

def convert_to_scenario_rollouts(outputs, batch):
    """
    Convert model outputs to scenario rollouts.
    
    Args:
        outputs: Dictionary containing model outputs.
        batch: The data batch.
        
    Returns:
        Scenario rollouts.
    """
    device = 'cpu'
    pred_traj = outputs['pred_traj_10hz'].to(device)
    pred_z = outputs['pred_z_10hz'].to(device)
    pred_head = outputs['pred_head_10hz'].to(device)

    scenario_rollouts = get_scenario_rollouts(
        scenario_id=get_scenario_id_int_tensor(
        outputs['scenario_id'], device=device
        ),
        agent_id=batch["agent"]["id"][batch["agent"]["train_mask"]],
        agent_batch=torch.zeros_like(batch["agent"]["id"][batch["agent"]["train_mask"]], device=device),
        pred_traj=pred_traj,
        pred_z=pred_z,
        pred_head=pred_head,
    )
    return scenario_rollouts

def visualize_rollouts(scenario_rollouts, scenario_id, tf_record_dir, output_dir, sim_step):
    """
    Visualize scenario rollouts.
    """
    tf_record_path = f'{tf_record_dir}/{scenario_id}.tfrecords'
    save_dir = Path(output_dir) / 'vis'
    
    _vis = VisWaymo(scenario_path=tf_record_path, save_dir=save_dir, vis_ghost_gt=True, save_gt_video=False, n_step=sim_step+11)
    _vis.save_video_scenario_rollout(scenario_rollouts[0], 1)
def visualize_long_rollouts(batch, long_rollouts, scenario_id, output_dir, **kwargs):
    save_dir = Path(output_dir) / 'vis'
    # long_rollouts.update({'agent_labels': ag_ids})
    
    plot_val(
        data=batch,
        pred=long_rollouts,
        av_index=0 if 'av_index' not in kwargs else kwargs['av_index'],
        save_path=save_dir,
        suffix=f"_{kwargs.get('seed', '')}" if kwargs.get('seed', None) is not None else '',
        save_gif=True,
        plot_scene_image=False,
        plot_enter=True,
        limit_size=[75,75]
    )
def main():
    args = parse_args()

    if args.model_name == "smart":
        from src.rosettasim.eval.smart_rollout import run as run_smart_rollout

        run_smart_rollout(args)
        return

    configure_deterministic()

    # Resolve once in the parent process; workers receive the resolved config.
    args.seed = resolve_seed(args.seed)
    seed_everything(args.seed)

    model_name = get_model_name_from_path(args.model_path)
    if args.cache_dir is not None:
        args.cache_dir = os.path.join(args.cache_dir, model_name)

    # Load model
    tokenizer, model = load_pretrained_model(
        args.model_path, 
        None, 
        model_name, 
        ignore_mismatched_sizes=False, 
        use_flash_attn=args.use_flash_attn, 
        # attn_implementation="flash_attention_2",
        dtype=torch.bfloat16 if args.use_flash_attn else torch.float32, 
        device=args.device
    )
    
    data_args = {
        'val_raw_dir': args.val_raw_dir,
        'train_raw_dir': args.train_raw_dir,
        'mode': 'val',
        'train_max_num': args.train_max_num,
    }
    
    if args.rank ==0:
        CONSOLE.print(vars(args))

    data_module = make_val_data_module(tokenizer=tokenizer, data_args=data_args)
    # Data distrbution
    full_dataset = data_module['eval_dataset']
    total_samples = len(full_dataset)
    # Apply the sample limit globally before distributing indices to workers.
    my_indices = distributed_indices(
        total_samples,
        args.num_eval_samples,
        args.rank,
        args.world_size,
    )
    dataset_shard = torch.utils.data.Subset(full_dataset, my_indices)
    
    dataloader = DataLoader(dataset_shard, 
                            collate_fn=data_module['data_collator'],
                            batch_size=1, 
                            shuffle=False,
                            num_workers=args.num_workers)

    cnt = 0

    if args.seed_agent and args.num_rollout >1:
        raise ValueError("Currently do not support seed_agent with num_rollout >1")
    
    all_tf_name_paths = []
    all_rollouts = []
    for batch in dataloader:
        pred_head, pred_traj, pred_z, pred_valid, pred_state_10hz, pred_state_2hz, pred_pos_2hz, pred_heading_2hz = [], [], [], [], [], [], [], []
        outputs = {}
        batch = batch.to(model.device)
        model.eval()
        #     continue
        if args.rank ==0:
            CONSOLE.print(f"[yellow] Rank{args.rank} Evaluating scenario {cnt+1}/{len(dataloader)}: {batch.scenario_id[0]}")
        cnt += 1

        scenario_id = str(batch.scenario_id[0])

        # which other scenes share this worker or precede this one.
        seed_everything(args.seed)

        if args.cache_dir and os.path.exists(os.path.join(args.cache_dir, f"{batch.scenario_id[0]}.pkl")):
            print(f"Found cached rollout for scenario {batch.scenario_id[0]}, skipping simulation.")
            continue

        for _ in tqdm(range(args.num_rollout), leave=False, desc='Rollout ...'):
            with torch.no_grad():
                output = run_closed_loop_simulation(batch, model, args)
                pred_traj.append(output["pred_traj_10hz"])
                pred_z.append(output["pred_z_10hz"])
                pred_head.append(output["pred_head_10hz"])
                pred_valid.append(output["validate_mask_10hz"])
                pred_state_10hz.append(output["pred_state_10hz"])
                pred_state_2hz.append(output["pred_state_2hz"])
                pred_pos_2hz.append(output["pred_traj_2hz"])
                pred_heading_2hz.append(output["pred_head_2hz"])
        pred_traj = torch.stack(pred_traj, dim=1)  # [n_ag, n_rollout, n_step, 2]
        pred_z = torch.stack(pred_z, dim=1)  # [n_ag, n_rollout, n_step]
        pred_head = torch.stack(pred_head, dim=1)  # [n_ag, n_rollout, n_step]
        pred_valid = torch.stack(pred_valid, dim=1)  # [n_ag, n_rollout, n_step]
        pred_state_10hz = torch.stack(pred_state_10hz, dim=1)  # [n_ag, n_rollout, n_step]
        pred_state_2hz = torch.stack(pred_state_2hz, dim=1)  # [n_ag, n_rollout, n_step]
        pred_pos_2hz = torch.stack(pred_pos_2hz, dim=1)  # [n_ag, n_rollout, n_step, 2]
        pred_heading_2hz = torch.stack(pred_heading_2hz, dim=1)  # [n_ag, n_rollout, n_step]
        pred_ag_shape = output['pred_ag_shape']
        pred_ag_type = output['pred_ag_type']
        outputs.update({'scenario_id': batch.scenario_id})
        outputs.update({'pred_traj_10hz': pred_traj,
                        'pred_z_10hz': pred_z,
                        'pred_head_10hz': pred_head,
                        'pred_state_10hz': pred_state_10hz,
                        'pred_state_2hz': pred_state_2hz,
                        'pred_traj_2hz': pred_pos_2hz,
                        'pred_head_2hz': pred_heading_2hz,
                        })
        
        tf_record_path = f'{args.tf_record_dir}/{scenario_id}.tfrecords'
        
        if not args.seed_agent:
            rollouts = convert_to_scenario_rollouts(outputs, batch)
            all_rollouts.extend(rollouts)
        else:
            long_term_traj = dict(
                smart_pred_traj= pred_traj,
                smart_pred_z= pred_z,
                smart_pred_head= pred_head,
                smart_pred_state= dict(
                    pred_state_10hz= pred_state_10hz,
                    pred_state_2hz= pred_state_2hz,
                ),
                smart_valid= pred_valid,
                smart_ag_shape= pred_ag_shape,
                smart_ag_type= pred_ag_type,
                token_pos = pred_pos_2hz,
                token_head = pred_heading_2hz,
            )
            rollouts = get_scenario_long_term_rollouts(data=batch, **long_term_traj)
            all_rollouts.append(rollouts)
        if args.cache_dir:
            os.makedirs(args.cache_dir, exist_ok=True)
            save_path = os.path.join(args.cache_dir, f"{scenario_id}.pkl")
            with open(save_path, 'wb') as f:
                pickle.dump({'tf_record_path': tf_record_path, 'rollouts': rollouts}, f)
            continue

        if args.visualize:
            if args.seed_agent:
                visualization_rollouts = get_first_rollout_for_visualization(
                    rollouts,
                    history_state_2hz=batch['tokenized_agent']['state_idx'],
                    future_state_10hz=pred_state_10hz,
                )
                visualize_long_rollouts(
                    batch,
                    visualization_rollouts,
                    scenario_id,
                    args.output_dir,
                    seed=args.seed,
                    attr_tokenizer=model.get_model().grid_tokenizer,
                )
            else:
                visualize_rollouts(rollouts, scenario_id, args.tf_record_dir, args.output_dir, sim_step=args.sim_step)
        
        all_tf_name_paths.append(tf_record_path)
        

    if args.dist_dump_dir:
        # Distributed workers only persist intermediate shards.
        os.makedirs(args.dist_dump_dir, exist_ok=True)
        dump_path = os.path.join(args.dist_dump_dir, f"metrics_shard_{args.rank}.pkl")
        temp_dump_path = dump_path + ".tmp"
        print(f"[Rank {args.rank}] Dumping results to {dump_path}")
        with open(temp_dump_path, 'wb') as f:
            pickle.dump({
                'tf_name_paths': all_tf_name_paths,
                'rollouts': all_rollouts
            }, f)
        os.replace(temp_dump_path, dump_path)
        return

if __name__ == "__main__":
    main()
