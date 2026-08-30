# mostly borrow from infgen https://github.com/OrangeSodahub/InfGen/blob/main/infgen/datasets/preprocess.py
import os
import torch
import pickle
import numpy as np
from torch import nn
from typing import Dict, Sequence
from omegaconf import DictConfig
from torch.distributions import Categorical
from torch_geometric.data import HeteroData
from src.smart.utils import (
    cal_polygon_contour,
    transform_to_local,
    wrap_angle,
)
SHIFT = 5
AGENT_SHAPE = {
    'vehicle':      [4.3, 1.8, 1.],
    'pedstrain':    [0.5, 0.5, 1.],
    'cyclist':      [1.9, 0.5, 1.],
}
AGENT_TYPE = ['veh', 'ped', 'cyc', 'seed']
AGENT_STATE = ['invalid', 'valid', 'enter', 'exit']

class TokenProcessor(nn.Module):

    def __init__(self, 
                 map_token_file: str,
                 agent_token_file: str,
                 map_token_sampling: DictConfig,
                 agent_token_sampling: DictConfig,
                 predict_state: bool=False,
                 state_token: Dict[str, int]=dict(invalid=0, valid=1, enter=2, exit=3),
                 **kwargs):
        super(TokenProcessor, self).__init__()
        
        self.map_token_sampling = map_token_sampling
        self.agent_token_sampling = agent_token_sampling

        module_dir = os.path.dirname(__file__)
        self.init_agent_token(os.path.join(module_dir, agent_token_file))
        self.init_map_token(os.path.join(module_dir, map_token_file))
        self.n_token_agent = self.agent_token_all_veh.shape[0]
        self.disable_invalid = not predict_state


        # define agent states
        self.invalid_state = int(state_token['invalid'])
        self.valid_state = int(state_token['valid'])
        self.enter_state = int(state_token['enter'])
        self.exit_state = int(state_token['exit'])

        self.noise = False
        self.disturb = False
        self.shift = 5
        self.current_step = 10

        # debugging
        self.debug_data = None
    def init_map_token(self, map_token_traj_path, argmin_sample_len=3) -> None:
        map_token_traj = pickle.load(open(map_token_traj_path, "rb"))["traj_src"]
        indices = torch.linspace(
            0, map_token_traj.shape[1] - 1, steps=argmin_sample_len
        ).long()

        self.register_buffer(
            "map_token_traj_src",
            torch.tensor(map_token_traj, dtype=torch.float32).flatten(1, 2),
            persistent=False,
        )  # [n_token, 11*2]

        self.register_buffer(
            "map_token_sample_pt",
            torch.tensor(map_token_traj[:, indices], dtype=torch.float32).unsqueeze(0),
            persistent=False,
        )  # [1, n_token, 3, 2]

    def init_agent_token(self, agent_token_path) -> None:
        agent_token_data = pickle.load(open(agent_token_path, "rb"))
        for k, v in agent_token_data["token_all"].items():
            v = torch.tensor(v, dtype=torch.float32)
            # [n_token, 6, 4, 2], countour, 10 hz
            self.register_buffer(f"agent_token_all_{k}", v, persistent=False)
    def forward(self, data):
        """
        Each pkl data represents a extracted scenario from raw tfrecord data
        """
        # data['agent']['av_index'] = data['agent']['av_idx']
        tokenized_agent = self._tokenize_agent(data)
        # av_index = int(tokenized_agent['agent']['av_idx'])
        # tokenized_agent['ego_pos'] = tokenized_agent['agent']['token_pos'][[av_index]]
        # tokenized_agent['ego_heading'] = tokenized_agent['agent']['token_heading'][[av_index]]

        tokenized_map = self.tokenize_map(data)
        # some of the keys in infgen are misaligned with our smart
        # tokenized_agent['agent']['sampled_idx'] = tokenized_agent['agent']['token_idx']
        return tokenized_map, tokenized_agent

    @staticmethod
    def clean_heading(valid: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
        valid_pairs = valid[:, :-1] & valid[:, 1:]
        for i in range(heading.shape[1] - 1):
            heading_diff = torch.abs(wrap_angle(heading[:, i] - heading[:, i + 1]))
            change_needed = (heading_diff > 1.5) & valid_pairs[:, i]
            heading[:, i + 1][change_needed] = heading[:, i][change_needed]
        return heading

    def _extrapolate_agent_to_prev_token_step(self, valid, pos, heading, vel) -> Sequence[torch.Tensor]:
        # [n_agent], max will give the first True step
        first_valid_step = torch.max(valid, dim=1).indices

        for i, t in enumerate(first_valid_step):  # extrapolate to previous 5th step.
            n_step_to_extrapolate = t % self.shift
            if (t == self.current_step) and (not valid[i, self.current_step - self.shift]):
                # such that at least one token is valid in the history.
                n_step_to_extrapolate = self.shift

            if n_step_to_extrapolate > 0:
                vel[i, t - n_step_to_extrapolate : t] = vel[i, t]
                valid[i, t - n_step_to_extrapolate : t] = True
                heading[i, t - n_step_to_extrapolate : t] = heading[i, t]

                for j in range(n_step_to_extrapolate):
                    pos[i, t - j - 1] = pos[i, t - j] - vel[i, t] * 0.1

        return valid, pos, heading, vel

    def _get_agent_shape(self, agent_type_masks: dict) -> torch.Tensor:
        agent_shape = 0.
        for type, type_mask in agent_type_masks.items():
            if type == 'veh': width = 2.; length = 4.8
            if type == 'ped': width = 1.; length = 2.
            if type == 'cyc': width = 1.; length = 1.
            agent_shape += torch.stack([width * type_mask, length * type_mask], dim=-1)

        return agent_shape

    def _get_token_traj_all(self, agent_type_masks: dict) -> torch.Tensor:
        token_traj_all = 0.
        for type, type_mask in agent_type_masks.items():
            token_traj_all += type_mask[:, None, None, None, None] * (
                getattr(self, f'agent_token_all_{type}').unsqueeze(0)
            )
        return token_traj_all

    def _tokenize_agent(self, data):

        # get raw data
        valid_mask = data['agent']['valid_mask']                      # [n_agent, n_step]
        agent_heading = data['agent']['heading']                      # [n_agent, n_step]
        agent_pos = data['agent']['position'][..., :2].contiguous()   # [n_agent, n_step, 2]
        agent_vel = data['agent']['velocity']                         # [n_agent, n_step, 2]
        agent_type = data['agent']['type']
        # agent_category = data['agent']['category']

        n_agent, n_all_step = valid_mask.shape

        agent_type_masks = {
            "veh": agent_type == 0,
            "ped": agent_type == 1,
            "cyc": agent_type == 2,
        }
        agent_heading = self.clean_heading(valid_mask, agent_heading)
        agent_shape = self._get_agent_shape(agent_type_masks)
        token_traj_all = self._get_token_traj_all(agent_type_masks) 
        valid_mask, agent_pos, agent_heading, agent_vel = self._extrapolate_agent_to_prev_token_step(
            valid_mask, agent_pos, agent_heading, agent_vel
        )
        token_traj = token_traj_all[:, :, -1, ...]
        data['agent']['token_traj_all'] = token_traj_all     # [n_agent, n_token, 6, 4, 2]
        data['agent']['token_traj'] = token_traj             # [n_agent, n_token, 4, 2]

        valid_mask_shift = valid_mask.unfold(1, self.shift + 1, self.shift)
        token_valid_mask = valid_mask_shift[:, :, 0] * valid_mask_shift[:, :, -1]


        # index: [n_agent, n_step] contour: [n_agent, n_step, 4, 2]
        token_index, token_contour, token_all = self._match_agent_token(
            valid_mask, agent_pos, agent_heading, agent_shape, token_traj, None # token_traj_all
        )

        traj_pos = traj_heading = None
        if len(token_all) > 0:
            traj_pos = token_all.mean(dim=3)  # [n_agent, n_step, 6, 2]
            diff_xy = token_all[..., 0, :] - token_all[..., 3, :]
            traj_heading = torch.arctan2(diff_xy[..., 1], diff_xy[..., 0])
        token_pos = token_contour.mean(dim=2)  # [n_agent, n_step, 2]
        diff_xy = token_contour[:, :, 0, :] - token_contour[:, :, 3, :]
        token_heading = torch.arctan2(diff_xy[:, :, 1], diff_xy[:, :, 0])



        # ! compute agent states
        bos_index = torch.argmax(token_valid_mask.long(), dim=1)
        eos_index = token_valid_mask.shape[1] - 1 - torch.argmax(torch.flip(token_valid_mask.long(), dims=[1]), dim=1)
        state_index = torch.ones_like(token_index)  # init with all valid
        step_index = torch.arange(state_index.shape[1])[None].repeat(state_index.shape[0], 1).to(token_index.device)
        state_index[step_index == bos_index[:, None]] = self.enter_state
        state_index[step_index == eos_index[:, None]] = self.exit_state
        state_index[(step_index < bos_index[:, None]) | (step_index > eos_index[:, None])] = self.invalid_state
        # ! IMPORTANT: if the last step is exit token, should convert it back to valid token
        state_index[state_index[:, -1] == self.exit_state, -1] = self.valid_state

        # update token attributions according to state tokens
        token_valid_mask[state_index == self.enter_state] = False
        token_pos[state_index == self.invalid_state] = 0.
        token_heading[state_index == self.invalid_state] = 0.
        for i in range(self.shift, agent_pos.shape[1], self.shift):
            is_bos = state_index[:, i // self.shift - 1] == self.enter_state
            token_pos[is_bos, i // self.shift - 1] = agent_pos[is_bos, i].clone()
            # token_heading[is_bos, i // self.shift - 1] = agent_heading[is_bos, i].clone()
        token_index[state_index == self.invalid_state] = -100
        token_index[state_index == self.enter_state] = -100



        raw_token_valid_mask = token_valid_mask.clone()
        if not self.disable_invalid:
            token_valid_mask = torch.ones_like(token_valid_mask).bool()



        # reset agent shapes
        # for i in range(n_agent):
        #     bos_shape_index = torch.nonzero(torch.all(data['agent']['shape'][i] != 0., dim=-1))[0]
        #     data['agent']['shape'][i, :] = data['agent']['shape'][i, bos_shape_index]
        # if torch.any(torch.all(data['agent']['shape'][i] == 0., dim=-1)):
        #     raise ValueError(f"Found invalid shape values.")

        # compute mean height values for each scenario
        raw_height = data['agent']['position'][:, self.current_step, 2]
        valid_height = raw_token_valid_mask[:, 1].bool()
        veh_mean_z = raw_height[agent_type_masks['veh'] & valid_height].mean()
        ped_mean_z = raw_height[agent_type_masks['ped'] & valid_height].mean().nan_to_num_(veh_mean_z)  # FIXME: hard code
        cyc_mean_z = raw_height[agent_type_masks['cyc'] & valid_height].mean().nan_to_num_(veh_mean_z)

        # output
        data['agent']['sampled_idx'] = token_index
        data['agent']['state_idx'] = state_index
        data['agent']['token_contour'] = token_contour
        data['agent']['traj_pos'] = traj_pos
        data['agent']['traj_heading'] = traj_heading
        data['agent']['token_pos'] = token_pos
        data['agent']['token_heading'] = token_heading
        data['agent']['agent_valid_mask'] = token_valid_mask # (a, t)
        data['agent']['raw_agent_valid_mask'] = raw_token_valid_mask
        data['agent']['raw_height'] = dict(veh=veh_mean_z,
                                           ped=ped_mean_z,
                                           cyc=cyc_mean_z)
        for type in ['veh', 'ped', 'cyc']:
            data['agent'][f'trajectory_token_{type}'] = getattr(
                self, f'agent_token_all_{type}')  # [n_token, 6, 4, 2]

        return data['agent']

    def _match_agent_token(self, valid_mask, pos, heading, shape, token_traj, token_traj_all=None):
        """
        Parameters:
        valid_mask (torch.Tensor): Validity mask for agents over time. Shape: (n_agent, n_step)
        pos (torch.Tensor): Positions of agents at each time step. Shape: (n_agent, n_step, 3)
        heading (torch.Tensor): Headings of agents at each time step. Shape: (n_agent, n_step)
        shape (torch.Tensor): Shape information of agents. Shape: (n_agent, 3)
        token_traj (torch.Tensor): Token trajectories for agents. Shape: (n_agent, n_token, 4, 2)
        token_traj_all (torch.Tensor): Token trajectories for all agents. Shape: (n_agnet, n_token_all, n_contour, 4, 2)

        Returns:
        tuple: Contains token indices and contours for agents.
        """

        n_agent, n_step = valid_mask.shape

        # agent_token_src = self.trajectory_token[category]
        # if self.shift <= 2:
        #     if category == 'veh':
        #         width = 1.0
        #         length = 2.4
        #     elif category == 'cyc':
        #         width = 0.5
        #         length = 1.5
        #     else:
        #         width = 0.5
        #         length = 0.5
        # else:
        #     if category == 'veh':
        #         width = 2.0
        #         length = 4.8
        #     elif category == 'cyc':
        #         width = 1.0
        #         length = 2.0
        #     else:
        #         width = 1.0
        #         length = 1.0

        _, n_token, token_contour_dim, feat_dim = token_traj.shape
        # agent_token_src = agent_token_src.reshape(1, token_num * token_contour_dim, feat_dim).repeat(agent_num, 0)

        token_index_list = []
        token_contour_list = []
        token_all = []

        prev_heading = heading[:, 0]
        prev_pos = pos[:, 0]
        prev_token_idx = None
        for i in range(self.shift, n_step, self.shift):  # [5, 10, 15, ..., 90]
            _valid_mask = valid_mask[:, i - self.shift] & valid_mask[:, i]
            # transformation
            theta = prev_heading
            cos, sin = theta.cos(), theta.sin()
            rot_mat = theta.new_zeros(n_agent, 2, 2)
            rot_mat[:, 0, 0] = cos
            rot_mat[:, 0, 1] = sin
            rot_mat[:, 1, 0] = -sin
            rot_mat[:, 1, 1] = cos
            agent_token_world = torch.bmm(token_traj.flatten(1, 2), rot_mat).reshape(*token_traj.shape)
            agent_token_world += prev_pos[:, None, None, :]

            cur_contour = cal_polygon_contour(pos[:, i], heading[:, i], shape)  # [n_agent, 4, 2]
            agent_token_index = torch.argmin(
                torch.norm(agent_token_world - cur_contour[:, None, ...], dim=-1).sum(-1), dim=-1
            )
            agent_token_contour = agent_token_world[torch.arange(n_agent), agent_token_index]  # [n_agent, 4, 2]
            # agent_token_index = torch.from_numpy(np.argmin(
            #     np.mean(np.sqrt(np.sum((cur_contour[:, None, ...] - agent_token_world.numpy()) ** 2, axis=-1)), axis=2),
            #     axis=-1))

            # except for the first timestep TODO
            if prev_token_idx is not None and self.noise:
                same_idx = prev_token_idx == agent_token_index
                same_idx[:] = True
                topk_indices = np.argsort(
                    np.mean(np.sqrt(np.sum((cur_contour[:, None, ...] - agent_token_world.numpy()) ** 2, axis=-1)),
                            axis=2), axis=-1)[:, :5]
                sample_topk = np.random.choice(range(0, topk_indices.shape[1]), topk_indices.shape[0])
                agent_token_index[same_idx] = \
                    torch.from_numpy(topk_indices[np.arange(topk_indices.shape[0]), sample_topk])[same_idx]

            # update prev_heading
            prev_heading = heading[:, i].clone()
            diff_xy = agent_token_contour[:, 0] - agent_token_contour[:, 3]
            prev_heading[_valid_mask] = torch.arctan2(diff_xy[:, 1], diff_xy[:, 0])[_valid_mask]

            # update prev_pos
            prev_pos = pos[:, i].clone()
            prev_pos[_valid_mask] = agent_token_contour.mean(dim=1)[_valid_mask]

            prev_token_idx = agent_token_index
            token_index_list.append(agent_token_index)
            token_contour_list.append(agent_token_contour)

            # calculate tokenized trajectory
            if token_traj_all is not None:
                agent_token_all_world = torch.bmm(token_traj_all.flatten(1, 3), rot_mat).reshape(*token_traj_all.shape)
                agent_token_all_world += prev_pos[:, None, None, None, :]
                agent_token_all = agent_token_all_world[torch.arange(n_agent), agent_token_index]  # [n_agent, 6, 4, 2]
                token_all.append(agent_token_all)

        token_index = torch.stack(token_index_list, dim=1)      # [n_agent, n_step]
        token_contour = torch.stack(token_contour_list, dim=1)  # [n_agent, n_step, 4, 2]
        if len(token_all) > 0:
            token_all = torch.stack(token_all, dim=1)  # [n_agent, n_step, 6, 4, 2]

        # sanity check
        assert tuple(token_index.shape) == (n_agent, n_step // self.shift), \
            f'Invalid token_index shape, got {token_index.shape}'
        assert tuple(token_contour.shape )== (n_agent, n_step // self.shift, token_contour_dim, feat_dim), \
            f'Invalid token_contour shape, got {token_contour.shape}'

        # extra matching
        # if not self.training:
        #     theta = heading[extra_mask, self.current_step - 1]
        #     prev_pos = pos[extra_mask, self.current_step - 1]
        #     cur_pos = pos[extra_mask, self.current_step]
        #     cur_heading = heading[extra_mask, self.current_step]
        #     cos, sin = theta.cos(), theta.sin()
        #     rot_mat = theta.new_zeros(extra_mask.sum(), 2, 2)
        #     rot_mat[:, 0, 0] = cos
        #     rot_mat[:, 0, 1] = sin
        #     rot_mat[:, 1, 0] = -sin
        #     rot_mat[:, 1, 1] = cos
        #     agent_token_world = torch.bmm(torch.from_numpy(token_last).to(torch.float), rot_mat).reshape(
        #         extra_mask.sum(), token_num, token_contour_dim, feat_dim)
        #     agent_token_world += prev_pos[:, None, None, :]

        #     cur_contour = cal_polygon_contour(cur_pos[:, 0], cur_pos[:, 1], cur_heading, width, length)
        #     agent_token_index = torch.from_numpy(np.argmin(
        #         np.mean(np.sqrt(np.sum((cur_contour[:, None, ...] - agent_token_world.numpy()) ** 2, axis=-1)), axis=2),
        #         axis=-1))
        #     token_contour_select = agent_token_world[torch.arange(extra_mask.sum()), agent_token_index]

        #     token_index[extra_mask, 1] = agent_token_index
        #     token_contour[extra_mask, 1] = token_contour_select

        return token_index, token_contour, token_all

    def tokenize_map(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        traj_pos = data["map_save"]["traj_pos"]  # [n_pl, 3, 2]
        traj_theta = data["map_save"]["traj_theta"]  # [n_pl]

        traj_pos_local, _ = transform_to_local(
            pos_global=traj_pos,  # [n_pl, 3, 2]
            head_global=None,  # [n_pl, 1]
            pos_now=traj_pos[:, 0],  # [n_pl, 2]
            head_now=traj_theta,  # [n_pl]
        )
        # [1, n_token, 3, 2] - [n_pl, 1, 3, 2]
        dist = torch.sum(
            (self.map_token_sample_pt - traj_pos_local.unsqueeze(1)) ** 2,
            dim=(-2, -1),
        )  # [n_pl, n_token]

        if self.training and (self.map_token_sampling.num_k > 1):
            topk_dists, topk_indices = torch.topk(
                dist,
                self.map_token_sampling.num_k,
                dim=-1,
                largest=False,
                sorted=False,
            )  # [n_pl, K]

            topk_logits = (-1e-6 - topk_dists) / self.map_token_sampling.temp
            _samples = Categorical(logits=topk_logits).sample()  # [n_pl] in K
            token_idx = topk_indices[torch.arange(len(_samples)), _samples].contiguous()
        else:
            token_idx = torch.argmin(dist, dim=-1)

        tokenized_map = {
            "position": traj_pos[:, 0].contiguous(),  # [n_pl, 2]
            "orientation": traj_theta,  # [n_pl]
            "token_idx": token_idx,  # [n_pl]
            "token_traj_src": self.map_token_traj_src,  # [n_token, 11*2]
            "type": data["pt_token"]["type"].long(),  # [n_pl]
            "pl_type": data["pt_token"]["pl_type"].long(),  # [n_pl]
            "light_type": data["pt_token"]["light_type"].long(),  # [n_pl]
            "batch": data["pt_token"]["batch"],  # [n_pl]
        }
        return tokenized_map
