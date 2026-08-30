from src.rosettasim.eval.rte.features import MetricFeatures,aggregate_log_metric_features,LogDistributions,_get_log_distributions,output_to_rollouts,ScenarioRollouts,_reduce_mean,configure_metric_shift
from torchmetrics import Metric
import torch
import os
from src.rosettasim.utils import CONSOLE
from typing import Dict, List, Optional
from src.rosettasim.eval.rte.protos import scenario_pb2, long_metrics_pb2
from torch import Tensor
from google.protobuf import text_format
import json
from src.rosettasim.eval.rte.waymax import compute_scenario_metrics_for_bundle,compute_scenario_metrics_for_bundle_judge
from src.rosettasim.eval.rte.retrieval import get_latent_from_cache
import pickle
from waymo_open_dataset.protos import sim_agents_metrics_pb2
from pathlib import Path

RTE_METRIC_CONFIG = Path(__file__).resolve().parent / 'configs' / 'rte_metric_config.textproto'

class SimMetric(Metric):

    log_features: MetricFeatures

    def __init__(
            self,
            prefix: str='long',
            max_num_objects = 128,
            log_features_dir: str='data/waymo_processed/log_features/',
            config_path: Optional[str]=None,
            judge_latent_path: str = '/tmp/xly_tmp/waymo_sd_latents/waymo_sd_latents',
            judge_model: torch.nn.Module = None,
            your_model_name = None, # just a placeholder should be clean in the future
            compute_on_cpu=False, 
            sync_on_compute=False,
            dist_sync_on_step=False,
            log_features: Optional[MetricFeatures]=None,
            shift: int=5,
            lw: float=0.25,
            top_k: int=10,
            validation_data_dir: Optional[str]=None,
            backend: str='waymax',
            feature_device: Optional[str]=None,
            feature_chunk_size: int=16,
    ) -> None:
        super().__init__(compute_on_cpu=compute_on_cpu,
                         sync_on_compute=sync_on_compute,
                         dist_sync_on_step=dist_sync_on_step )
        assert prefix in ('long', 'standard'), f'Only support `long` or `standard` prefix, got {prefix}'
        if backend not in {'waymax', 'trajtok'}:
            raise ValueError(f'Unsupported RTE backend: {backend}')
        self.judge_model = judge_model
        self.prefix = prefix
        self.backend = backend
        self.feature_device = feature_device
        if feature_chunk_size <= 0:
            raise ValueError('feature_chunk_size must be positive')
        self.feature_chunk_size = feature_chunk_size
        if shift <= 0:
            raise ValueError(f'shift must be positive, got {shift}')
        if top_k <= 0:
            raise ValueError(f'top_k must be positive, got {top_k}')
        self.shift = shift
        self.lw = lw
        self.top_k = top_k
        self.validation_data_dir = validation_data_dir
        configure_metric_shift(shift)
        if prefix=='long':
            from src.rosettasim.eval.rte.features import _METRIC_FIELD_NAMES_BY_BUCKET
            self.metrics_config = self.load_metrics_config_long(config_path)
            self.field_names = [
                "metametric",
                "angular_acceleration_likelihood",
                "angular_speed_likelihood",
                "linear_acceleration_likelihood",
                "linear_speed_likelihood",
                'collision_indication_likelihood',
                'distance_to_nearest_object_likelihood',
                'time_to_collision_likelihood',
                'distance_to_road_edge_likelihood',
                'offroad_indication_likelihood',
                'num_placement_likelihood',
                'num_removement_likelihood',
                'distance_placement_likelihood',
                'distance_removement_likelihood',
                'simulated_offroad_rate',
                'simulated_collision_rate',        
                "average_displacement_error",
                "min_average_displacement_error",       
            ]
            self.add_state('placement_valid_scenario_counter', default=torch.tensor(0.), dist_reduce_fx='sum')
            self.add_state('removement_valid_scenario_counter', default=torch.tensor(0.), dist_reduce_fx='sum')
            if judge_model is not None:
                self.latent_scenario_id_list, agent_mu_latent_tensor, lane_mu_latent_tensor, agent_log_var_latent_tensor, lane_log_var_latent_tensor = get_latent_from_cache(judge_latent_path, scen_name_list=None, num_samples=None, devices=judge_model.device)
                self.cache_agent_dis = (agent_mu_latent_tensor, agent_log_var_latent_tensor)
                self.cache_lane_dis = (lane_mu_latent_tensor, lane_log_var_latent_tensor)
                # preload the log features 
                # self.log_features_dir = cache_log_features_hash(log_features_dir)
                self.log_features_dir = log_features_dir
                #! debug Feb.1
                # get log features
                self.log_features = log_features
                if self.log_features is not None:
                    self._compute_distributions()
                    CONSOLE.log(f"Calculated log distributions:\n{self.log_distributions}")
                #! end debug Feb.1

                #! debug for rebuttal, get ego-traj
                # from rebuttal.ego_traj import get_av_traj
                # av_traj_list = []
                # for scenario_id in tqdm(self.latent_scenario_id_list):
                #     av_traj = get_av_traj(scenario_id+'.pkl')
                #     av_traj_list.append(av_traj)
                # import pdb; pdb.set_trace()
                #! end debug
            else:
                # get log features
                log_features_path = os.path.join(log_features_dir, 'total_features.pkl')

                if not os.path.exists(log_features_path):
                    CONSOLE.log('[on yellow] Log features does not exist, loading now ... [/]')
                    log_features = aggregate_log_metric_features(log_features_dir)
                else:
                    log_features = MetricFeatures.from_file(log_features_path)
                    CONSOLE.log(f'Loaded log features from {log_features_path}')
                self.log_features = log_features
                
                self._compute_distributions()
                
                CONSOLE.log(f"Calculated log distributions:\n{self.log_distributions}")
                
        elif prefix=='standard':
            from waymo_open_dataset.wdl_limited.sim_agents_metrics.metrics import _METRIC_FIELD_NAMES_BY_BUCKET
            self.field_names = [
                "metametric",
                "angular_acceleration_likelihood",
                "angular_speed_likelihood",
                "linear_acceleration_likelihood",
                "linear_speed_likelihood",
                'collision_indication_likelihood',
                'distance_to_nearest_object_likelihood',
                'time_to_collision_likelihood',
                'distance_to_road_edge_likelihood',
                'offroad_indication_likelihood',
                'simulated_offroad_rate',
                'simulated_collision_rate',        
                "average_displacement_error",
                "min_average_displacement_error",       
            ]
            self.log_distributions = None
            self.metrics_config = self.load_metrics_config_standard()
        for k in self.field_names:
            self.add_state(k, default=torch.tensor(0.), dist_reduce_fx='sum')
            self.add_state(f'{k}_long', default=[], dist_reduce_fx='cat')
        self.add_state('scenario_counter', default=torch.tensor(0.), dist_reduce_fx='sum')
        self._METRIC_FIELD_NAMES_BY_BUCKET = _METRIC_FIELD_NAMES_BY_BUCKET
        self.jit_metrics = None
        if backend == 'waymax':
            import dataclasses
            import functools
            import jax
            from waymax import config as _config
            from waymax import dynamics
            from waymax import env as _env
            from waymax.config import MetricsConfig

            env = _env.MultiAgentEnvironment(
                dynamics_model=dynamics.StateDynamics(),
                config=dataclasses.replace(
                    _config.EnvironmentConfig(),
                    max_num_objects=max_num_objects,
                    controlled_object=_config.ObjectType.VALID,
                    init_steps=11,
                    metrics=MetricsConfig([
                        'wosac_kinematic',
                        'distance_to_nearest_object',
                        'times_to_collision',
                        'distance_to_road_edge',
                    ] + ([] if prefix == 'long' else ['ade'])),
                ),
            )
            self.jit_metrics = jax.jit(functools.partial(env.metrics))

    def _compute_distributions(self):
        self.log_distributions = LogDistributions(
            linear_speed = _get_log_distributions('linear_speed',
                self.metrics_config.linear_speed, self.log_features.linear_speed,
            ),
            linear_acceleration = _get_log_distributions('linear_acceleration',
                self.metrics_config.linear_acceleration, self.log_features.linear_acceleration,
            ),
            angular_speed = _get_log_distributions('angular_speed',
                self.metrics_config.angular_speed, self.log_features.angular_speed,
            ),
            angular_acceleration = _get_log_distributions('angular_acceleration',
                self.metrics_config.angular_acceleration, self.log_features.angular_acceleration,
            ),
            distance_to_nearest_object = _get_log_distributions('distance_to_nearest_object',
                self.metrics_config.distance_to_nearest_object, self.log_features.distance_to_nearest_object,
            ),
            collision_indication = _get_log_distributions('collision_indication',
                self.metrics_config.collision_indication,
                torch.any(
                    torch.where(self.log_features.valid, self.log_features.collision_per_step, False), dim=1
                )[..., None],  # add a dummy time dimension
                estimate_method = 'bernoulli',
            ),
            time_to_collision = _get_log_distributions('time_to_collision',
                self.metrics_config.time_to_collision, self.log_features.time_to_collision,
            ),
            num_placement = _get_log_distributions('num_placement',
                self.metrics_config.num_placement, self.log_features.num_placement.float(),
            ),
            num_removement = _get_log_distributions('num_removement',
                self.metrics_config.num_removement, self.log_features.num_removement.float(),
            ),
            distance_placement = _get_log_distributions('distance_placement',
                self.metrics_config.distance_placement, self.log_features.distance_placement,
            ),
            distance_removement = _get_log_distributions('distance_removement',
                self.metrics_config.distance_removement, self.log_features.distance_removement,
            ),
            distance_to_road_edge=_get_log_distributions('distance_to_road_edge',
                self.metrics_config.distance_to_road_edge, self.log_features.distance_to_road_edge,
            ) ,
            
            offroad_indication=_get_log_distributions('offroad_indication', 
                                                      self.metrics_config.offroad_indication,
                                                        torch.any(torch.where(self.log_features.valid, self.log_features.offroad_per_step, False), dim=1)[..., None],  # add a dummy time dimension
                                                        estimate_method = 'bernoulli',
            )
            
        )
        if self.feature_device is not None:
            self.log_distributions = self.log_distributions.to_device(
                self.feature_device
            )


    def _compute_scenario_metrics(
        self,
        scenario_tf,
        scenario_rollout: ScenarioRollouts,
        log_path: Optional[str] = None,
    ) -> long_metrics_pb2.SimAgentMetrics: # type: ignore
        scenario_id = Path(log_path).stem if log_path is not None else None
        scenario_log = None
        if self.backend == 'trajtok':
            if log_path is None:
                raise ValueError('TrajTok RTE requires a scenario TFRecord path')
            from src.rosettasim.eval.rte.trajtok import read_scenario_tfrecord

            scenario_log = read_scenario_tfrecord(
                log_path,
                expected_scenario_id=scenario_rollout.scenario_id,
            )
        if log_path is not None and self.prefix=='standard':
            if not os.path.exists(log_path):
                raise FileNotFoundError(f"Not found file {log_path}")
            import tensorflow as tf
            from src.rosettasim.eval.rte.waymax_tfwrapper import (
                compute_scenario_metrics_for_bundle_tfwrapper,
            )

            scenario_log = scenario_pb2.Scenario()
            for data in tf.data.TFRecordDataset([log_path], compression_type=''):
                scenario_log.ParseFromString(bytes(data.numpy()))
                break
            return compute_scenario_metrics_for_bundle_tfwrapper(
                self.metrics_config,
                self.jit_metrics,
                scenario_tf,
                scenario_rollout,
                scenario_log
            )
        elif self.judge_model is None:
            if self.backend == 'trajtok':
                from src.rosettasim.eval.rte.features import (
                    compute_scenario_metrics_for_bundle as compute_torch_metrics,
                )

                return compute_torch_metrics(
                    self.metrics_config,
                    self.log_distributions,
                    scenario_log,
                    scenario_rollout,
                )
            return compute_scenario_metrics_for_bundle(
                self.metrics_config, 
                self.log_distributions, 
                self.jit_metrics,
                scenario_tf,
                scenario_rollout,
                scenario_log=None,
                shift=self.shift,
            )
        elif self.judge_model is not None:

            if not self.validation_data_dir:
                raise RuntimeError('validation_data_dir is required when using a judge model.')
            with open(os.path.join(self.validation_data_dir, f'{scenario_id}.pkl'), 'rb') as f:
                scenario_data = pickle.load(f)
            # import pdb; pdb.set_trace()
            # object_type= scenario_rollout.joint_scenes[0].object_type
            #! debug for now, in place change
            # policy_data['agent']['type'] = object_type
            # av_index = scenario_data['av_idx']
            # torch.where(scenario_rollout.joint_scenes[0].object_id==scenario_rollout.joint_scenes[0].av_id)
            return compute_scenario_metrics_for_bundle_judge(
                self.metrics_config, 
                self.judge_model, 
                self.cache_agent_dis,
                self.cache_lane_dis,
                # scenario_id,
                scenario_data,
                self.jit_metrics,
                scenario_tf,
                scenario_rollout,
                self.log_features_dir,
                self.latent_scenario_id_list,
                self.log_distributions,
                shift=self.shift,
                lw=self.lw,
                top_k=self.top_k,
                feature_backend=self.backend,
                scenario_log=scenario_log,
                feature_device=self.feature_device,
                feature_chunk_size=self.feature_chunk_size,
                #! debug for rebuttal, pass ego traj
                # ego_av_traj = self.ego_av_traj
            )

    def compute_metrics(self, outputs: dict,
                        scenario_tf) -> List[long_metrics_pb2.SimAgentMetrics]: # type: ignore
        """
        `outputs` is a dict directly generated by predict models:
            >>> outputs = dict(
            >>>     scenario_id=get_scenario_id_int_tensor(data['scenario_id'], device),
            >>>     agent_id=agent_id,
            >>>     agent_batch=agent_batch,
            >>>     pred_traj=pred_traj,
            >>>     pred_z=pred_z,
            >>>     pred_head=pred_head,
            >>>     pred_shape=pred_shape,
            >>>     pred_type=pred_type,
            >>>     pred_state=pred_state,
            >>> )
        """
        scenario_rollouts = output_to_rollouts(outputs)
        log_paths: List[str] = outputs['tfrecord_path']
        pool_scenario_metrics = []
        for log_path, _scenario_rollout in zip(log_paths, scenario_rollouts):  # n_scenarios
            pool_scenario_metrics.append(
                self._compute_scenario_metrics(
                    scenario_tf, _scenario_rollout, log_path
                )
            )

        return pool_scenario_metrics

    def update(
            self,
            outputs: Optional[dict]=None,
            scenario_tf = None,
            metrics: Optional[List[long_metrics_pb2.SimAgentMetrics]]=None # type: ignore
        ) -> None:
        if self.backend == 'waymax' and scenario_tf is None:
            raise ValueError('scenario_tf is required for the Waymax backend')
        if metrics is None:
            assert outputs is not None, '`outputs` should not be None!'
            metrics = self.compute_metrics(outputs, scenario_tf)

        #  metrics: List [num of rollouts]
        for scenario_metrics in metrics:

            _scenario_metrics, _scenario_metrics_long = scenario_metrics

            self.scenario_counter += 1


            # float metrics
            self.metametric += _scenario_metrics.metametric
            self.average_displacement_error += (
                _scenario_metrics.average_displacement_error
            )
            self.min_average_displacement_error += (
                _scenario_metrics.min_average_displacement_error
            )
            self.linear_speed_likelihood += _scenario_metrics.linear_speed_likelihood
            self.linear_acceleration_likelihood += (
                _scenario_metrics.linear_acceleration_likelihood
            )
            self.angular_speed_likelihood += _scenario_metrics.angular_speed_likelihood
            self.angular_acceleration_likelihood += (
                _scenario_metrics.angular_acceleration_likelihood
            )
            self.distance_to_nearest_object_likelihood += (
                _scenario_metrics.distance_to_nearest_object_likelihood
            )
            self.distance_to_road_edge_likelihood += (
                _scenario_metrics.distance_to_road_edge_likelihood
            )
            self.collision_indication_likelihood += (
                _scenario_metrics.collision_indication_likelihood
            )
            self.offroad_indication_likelihood += (
                _scenario_metrics.offroad_indication_likelihood
            )
            self.time_to_collision_likelihood += (
                _scenario_metrics.time_to_collision_likelihood
            )
            self.simulated_collision_rate += _scenario_metrics.simulated_collision_rate
            self.simulated_offroad_rate += _scenario_metrics.simulated_offroad_rate

            # if it is standard metric we do not need to store long metrics and placement ones
            if self.prefix=='standard' or self.judge_model is None:
                continue

            if _scenario_metrics.distance_placement_likelihood > 0:
                self.placement_valid_scenario_counter += 1

            if _scenario_metrics.distance_removement_likelihood > 0:
                self.removement_valid_scenario_counter += 1

            self.num_placement_likelihood += (
                _scenario_metrics.num_placement_likelihood
            )
            self.num_removement_likelihood += (
                _scenario_metrics.num_removement_likelihood
            )
            self.distance_placement_likelihood += (
                _scenario_metrics.distance_placement_likelihood
            )
            self.distance_removement_likelihood += (
                _scenario_metrics.distance_removement_likelihood
            )
            
            # long metrics
            self.metametric_long.append(_scenario_metrics_long['metametric'])
            self.linear_speed_likelihood_long.append(_scenario_metrics_long['linear_speed_likelihood'])
            self.linear_acceleration_likelihood_long.append(
                _scenario_metrics_long['linear_acceleration_likelihood']
            )
            self.angular_speed_likelihood_long.append(_scenario_metrics_long['angular_speed_likelihood'])
            self.angular_acceleration_likelihood_long.append(
                _scenario_metrics_long['angular_acceleration_likelihood']
            )
            self.distance_to_nearest_object_likelihood_long.append(
                _scenario_metrics_long['distance_to_nearest_object_likelihood']
            )
            self.collision_indication_likelihood_long.append(
                _scenario_metrics_long['collision_indication_likelihood']
            )
            # map-related metrics
            self.distance_to_road_edge_likelihood_long.append(
                _scenario_metrics_long['distance_to_road_edge_likelihood']
            )
            self.offroad_indication_likelihood_long.append(
                _scenario_metrics_long['offroad_indication_likelihood']
            )
            self.time_to_collision_likelihood_long.append(
                _scenario_metrics_long['time_to_collision_likelihood']
            )
            self.num_placement_likelihood_long.append(
                _scenario_metrics_long['num_placement_likelihood']
            )
            self.num_removement_likelihood_long.append(
                _scenario_metrics_long['num_removement_likelihood']
            )
            self.distance_placement_likelihood_long.append(
                _scenario_metrics_long['distance_placement_likelihood']
            )
            self.distance_removement_likelihood_long.append(
                _scenario_metrics_long['distance_removement_likelihood']
            )

    def compute(self) -> Dict[str, Tensor]:
        metrics_dict = {}
        metrics_long_dict = {}
        for k in self.field_names:
            # float metrics
            if k not in ('distance_placement_likelihood', 'distance_removement_likelihood'):
                metrics_dict[k] = getattr(self, k) / max(self.scenario_counter, 1)
            if k == 'distance_placement_likelihood':
                metrics_dict[k] = getattr(self, k) / max(self.placement_valid_scenario_counter, 1)
            if k == 'distance_removement_likelihood':
                metrics_dict[k] = getattr(self, k) / max(self.removement_valid_scenario_counter, 1)
            # long metrics
            if len(getattr(self, f'{k}_long')) > 0:
                try:
                    metrics_long_dict[k] = _reduce_mean(torch.cat(getattr(self, f'{k}_long')), dim=0)
                except:
                    import pdb; pdb.set_trace()

        mean_metrics = long_metrics_pb2.SimAgentMetrics(
            scenario_id='', **metrics_dict,
        )
        final_metrics = self.aggregate_metrics_to_buckets(
            self.metrics_config, mean_metrics
        )
        mean_long_metrics = metrics_long_dict
        out_dict = {
            f"{self.prefix}/wosac/realism_meta_metric": final_metrics.realism_meta_metric,
            f"{self.prefix}/wosac/kinematic_metrics": final_metrics.kinematic_metrics,
            f"{self.prefix}/wosac/interactive_metrics": final_metrics.interactive_metrics,
            f"{self.prefix}/wosac/map_based_metrics": final_metrics.map_based_metrics,
            f"{self.prefix}/wosac/placement_based_metrics": final_metrics.placement_based_metrics,
            f"{self.prefix}/wosac/min_ade": final_metrics.min_ade,
            f"{self.prefix}/wosac/scenario_counter": int(self.scenario_counter),
        }
        for k in self.field_names:
            out_dict[f"{self.prefix}/wosac_likelihood/{k}"] = float(metrics_dict[k])
            
        if self.prefix=='long' and self.judge_model is not None:
            final_long_metrics = self.aggregate_metrics_long_to_buckets(
                self.metrics_config, mean_long_metrics
            )
            # This is for each windows
            out_dict.update({
                f"{self.prefix}/wosac_long/realism_meta_metric": [round(x, 4) for x in final_long_metrics['realism_meta_metric'].tolist()],
                f"{self.prefix}/wosac_long/kinematic_metrics": [round(x, 4) for x in final_long_metrics['kinematic_metrics'].tolist()],
                f"{self.prefix}/wosac_long/interactive_metrics": [round(x, 4) for x in final_long_metrics['interactive_metrics'].tolist()],
                f"{self.prefix}/wosac_long/map_based_metrics": [round(x, 4) for x in final_long_metrics['map_based_metrics'].tolist()],
                f"{self.prefix}/wosac_long/placement_based_metrics": [round(x, 4) for x in final_long_metrics['placement_based_metrics'].tolist()],
            })
            for k in self.field_names:
                if k not in metrics_long_dict:
                    continue
                out_dict[f"{self.prefix}/wosac_long_likelihood/{k}"] = [round(x, 4) for x in metrics_long_dict[k].tolist()]

        #! cal avg over each windows
        # out_dict.update({
        #     f"{self.prefix}/wosac_long/realism_meta_metric": float(final_long_metrics['realism_meta_metric'].mean().item()),
        #     f"{self.prefix}/wosac_long/kinematic_metrics": float(final_long_metrics['kinematic_metrics'].mean().item()),
        #     f"{self.prefix}/wosac_long/interactive_metrics": float(final_long_metrics['interactive_metrics'].mean().item()),
        #     f"{self.prefix}/wosac_long/map_based_metrics": float(final_long_metrics['map_based_metrics'].mean().item()),
        #     f"{self.prefix}/wosac_long/placement_based_metrics": float(final_long_metrics['placement_based_metrics'].mean().item()),
        # })
        # for k in self.field_names:
        #     if k not in metrics_long_dict:
        #         continue
        #     out_dict[f"{self.prefix}/wosac_long_likelihood/{k}"] = float(metrics_long_dict[k].mean().item())
        return out_dict

    def aggregate_metrics_to_buckets(
        self,
        config: long_metrics_pb2.SimAgentMetricsConfig, # type: ignore
        metrics: long_metrics_pb2.SimAgentMetrics # type: ignore
    ) -> long_metrics_pb2.SimAgentsBucketedMetrics: # type: ignore
        """Aggregates metrics into buckets for better readability."""
        bucketed_metrics = {}
        for bucket_name, fields_in_bucket in self._METRIC_FIELD_NAMES_BY_BUCKET.items():
            weighted_metric, weights_sum = 0.0, 0.0
            for field_name in fields_in_bucket:
                likelihood_field_name = field_name + '_likelihood'
                weight = getattr(config, field_name).metametric_weight
                metric_score = getattr(metrics, likelihood_field_name)
                weighted_metric += weight * metric_score
                weights_sum += weight
                # print(f'{bucket_name}, {field_name}: weight={weight}')
            if weights_sum == 0:
                weights_sum = 1  # FIXME: hack!!!
                raise ValueError('The bucket\'s weight sum is zero. Check your metrics'
                                ' config.')
            bucketed_metrics[bucket_name] = weighted_metric / weights_sum

        return long_metrics_pb2.SimAgentsBucketedMetrics(
                    realism_meta_metric=metrics.metametric,
                    kinematic_metrics=bucketed_metrics['kinematic'],
                    interactive_metrics=bucketed_metrics['interactive'],
                    map_based_metrics=bucketed_metrics['map_based'],
                    placement_based_metrics=bucketed_metrics['placement_based'] if self.prefix=='long' else None,
                    min_ade=metrics.min_average_displacement_error,
                    simulated_collision_rate=metrics.simulated_collision_rate,
                    simulated_offroad_rate=metrics.simulated_offroad_rate,
                )


    def aggregate_metrics_long_to_buckets(
        self,
        config: long_metrics_pb2.SimAgentMetricsConfig, # type: ignore
        metrics: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """Aggregates metrics into buckets for better readability."""
        bucketed_metrics = {}
        for bucket_name, fields_in_bucket in self._METRIC_FIELD_NAMES_BY_BUCKET.items():
            weighted_metric, weights_sum = torch.zeros(metrics['time_to_collision_likelihood'].shape[0]), 0.0
            for field_name in fields_in_bucket:
                likelihood_field_name = field_name + '_likelihood'
                weight = getattr(config, field_name).metametric_weight
                metric_score = metrics[likelihood_field_name]
                weighted_metric += weight * metric_score
                weights_sum += weight
            if weights_sum == 0:
                weights_sum = 1  # FIXME: hack!!!
            bucketed_metrics[bucket_name] = weighted_metric / weights_sum

        return dict(
                    realism_meta_metric=metrics['metametric'],
                    kinematic_metrics=bucketed_metrics['kinematic'],
                    interactive_metrics=bucketed_metrics['interactive'],
                    map_based_metrics=bucketed_metrics['map_based'],
                    placement_based_metrics=bucketed_metrics['placement_based'],
                )

    @staticmethod
    def load_metrics_config_long(config_path: Optional[str] = None,
                            ) -> long_metrics_pb2.SimAgentMetricsConfig: # type: ignore
        config_path = Path(config_path) if config_path else RTE_METRIC_CONFIG
        config = long_metrics_pb2.SimAgentMetricsConfig()
        with open(config_path, 'r') as f:
            text_format.Parse(f.read(), config)
        return config

    @staticmethod
    def load_metrics_config_standard() -> sim_agents_metrics_pb2.SimAgentMetricsConfig:
        import waymo_open_dataset.wdl_limited.sim_agents_metrics.metrics as wosac_metrics

        config_path = (
            Path(wosac_metrics.__file__).parent / "challenge_2024_config.textproto"
        )
        with open(config_path, "r") as f:
            config = sim_agents_metrics_pb2.SimAgentMetricsConfig()
            text_format.Parse(f.read(), config)
        return config

    def dumps(self, dir):
        from datetime import datetime

        timestamp = datetime.now().strftime("%m_%d_%H%M%S")

        results = self.compute()
        path = os.path.join(dir, f'{self.prefix}_{timestamp}.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=4)

        CONSOLE.log(f'Saved results to [bold][yellow]{path}')

def save_metrics_to_excel(results: Dict, output_path: str, prefix: str = 'long'):
    import pandas as pd

    excluded_behavior_fields = {
        'distance_removement',
        'distance_placement',
        'num_removement',
        'num_placement',
    }
    config_path = RTE_METRIC_CONFIG
    metrics_config = long_metrics_pb2.SimAgentMetricsConfig()
    with open(config_path, 'r') as f:
        text_format.Parse(f.read(), metrics_config)

    behavior_weights = {
        field.name: feature_config.metametric_weight
        for field, feature_config in metrics_config.ListFields()
        if field.name not in excluded_behavior_fields
    }
    behavior_weight_sum = sum(behavior_weights.values())
    if behavior_weight_sum <= 0:
        raise ValueError(f'Behavior metric weights sum to zero in {config_path}')

    metric_mapping = [
        ('angular_acceleration_likelihood', 'wosac_likelihood/angular_acceleration_likelihood'),
        ('angular_speed_likelihood', 'wosac_likelihood/angular_speed_likelihood'),
        ('linear_acceleration_likelihood', 'wosac_likelihood/linear_acceleration_likelihood'),
        ('linear_speed_likelihood', 'wosac_likelihood/linear_speed_likelihood'),
        ('kinematic_metrics', 'wosac/kinematic_metrics'),
        ('collision_indication_likelihood', 'wosac_likelihood/collision_indication_likelihood'),
        ('distance_to_nearest_object_likelihood', 'wosac_likelihood/distance_to_nearest_object_likelihood'),
        ('time_to_collision_likelihood', 'wosac_likelihood/time_to_collision_likelihood'),
        ('interactive_metrics', 'wosac/interactive_metrics'),
        ('distance_to_road_edge_likelihood', 'wosac_likelihood/distance_to_road_edge_likelihood'),
        ('offroad_indication_likelihood', 'wosac_likelihood/offroad_indication_likelihood'),
        ('map_metrics', 'wosac/map_based_metrics'),
        ('num_placement_likelihood', 'wosac_likelihood/num_placement_likelihood'),
        ('num_removement_likelihood', 'wosac_likelihood/num_removement_likelihood'),
        ('distance_placement_likelihood*', 'wosac_likelihood/distance_placement_likelihood'),
        ('distance_removement_likelihood*', 'wosac_likelihood/distance_removement_likelihood'),
        ('simulated_offroad_rate', 'wosac_likelihood/simulated_offroad_rate'),
        ('simulated_collision_rate', 'wosac_likelihood/simulated_collision_rate'),
        ('Traffic Flow Realism', None),
        ('Behavior Realism', None),
        ('RMM-F1', None),
    ]

    def scalar_likelihood(field_name: str) -> float:
        key = f'{prefix}/wosac_likelihood/{field_name}_likelihood'
        return float(results[key])

    traffic_flow_realism = (
        scalar_likelihood('num_placement')
        + scalar_likelihood('num_removement')
    ) / 2
    behavior_realism = sum(
        weight * scalar_likelihood(field_name)
        for field_name, weight in behavior_weights.items()
    ) / behavior_weight_sum
    realism_sum = traffic_flow_realism + behavior_realism
    rmm_f1 = (
        2 * traffic_flow_realism * behavior_realism / realism_sum
        if realism_sum != 0
        else 0.0
    )
    scalar_custom_metrics = {
        'Traffic Flow Realism': traffic_flow_realism,
        'Behavior Realism': behavior_realism,
        'RMM-F1': rmm_f1,
    }

    wosac_data = []
    for user_name, key_suffix in metric_mapping:
        value = (
            scalar_custom_metrics[user_name]
            if key_suffix is None
            else results.get(f'{prefix}/{key_suffix}')
        )
        wosac_data.append({'Metric': user_name, 'Value': value})
    df_wosac = pd.DataFrame(wosac_data)

    def long_likelihood(field_name: str) -> List[float]:
        key = f'{prefix}/wosac_long_likelihood/{field_name}_likelihood'
        return results.get(key, [])

    placement_values = long_likelihood('num_placement')
    removement_values = long_likelihood('num_removement')
    if len(placement_values) != len(removement_values):
        raise ValueError('Placement and removement metric step counts do not match')
    traffic_flow_long = [
        (placement + removement) / 2
        for placement, removement in zip(placement_values, removement_values)
    ]

    behavior_series = {
        field_name: long_likelihood(field_name)
        for field_name in behavior_weights
    }
    behavior_lengths = {len(values) for values in behavior_series.values()}
    if len(behavior_lengths) > 1:
        raise ValueError('Behavior metric step counts do not match')
    behavior_realism_long = [
        sum(
            behavior_weights[field_name] * behavior_series[field_name][step]
            for field_name in behavior_weights
        ) / behavior_weight_sum
        for step in range(next(iter(behavior_lengths), 0))
    ]
    if len(traffic_flow_long) != len(behavior_realism_long):
        raise ValueError('Traffic-flow and behavior metric step counts do not match')
    rmm_f1_long = [
        2 * traffic * behavior / (traffic + behavior)
        if traffic + behavior != 0
        else 0.0
        for traffic, behavior in zip(traffic_flow_long, behavior_realism_long)
    ]
    long_custom_metrics = {
        'Traffic Flow Realism': traffic_flow_long,
        'Behavior Realism': behavior_realism_long,
        'RMM-F1': rmm_f1_long,
    }

    wosac_long_data = []
    for user_name, key_suffix in metric_mapping:
        if key_suffix is None:
            values = long_custom_metrics[user_name]
        else:
            long_key_suffix = key_suffix.replace(
                'wosac_likelihood', 'wosac_long_likelihood'
            ).replace('wosac/', 'wosac_long/')
            values = results.get(f'{prefix}/{long_key_suffix}', [])
        if not isinstance(values, list):
            values = [values] if values is not None else []

        row = {'Metric': user_name}
        for i, value in enumerate(values):
            row[f'Step_{i}'] = value
        wosac_long_data.append(row)
    df_long = pd.DataFrame(wosac_long_data)

    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with pd.ExcelWriter(output_path) as writer:
            df_wosac.to_excel(
                writer, sheet_name='wosac', index=False, float_format='%.10f'
            )
            df_long.to_excel(
                writer,
                sheet_name='wosac_long_likelihood',
                index=False,
                float_format='%.10f',
            )
        CONSOLE.log(f'Saved metrics excel to [bold][yellow]{output_path}')
    except Exception as e:
        CONSOLE.log(f'[bold][red]Failed to save metrics excel: {e}')
