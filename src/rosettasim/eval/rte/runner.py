from __future__ import annotations

# Mostly based on the fast-eval_.py file
import os
import sys
import argparse
import multiprocessing as mp
from pathlib import Path

# Spawned workers import this module again. Keep their stdout quiet so the main
# process owns user-facing logs and the progress bar.
IS_MAIN_PROCESS = mp.current_process().name == 'MainProcess'
if not IS_MAIN_PROCESS:
    sys.stdout = open(os.devnull, 'w')

# These must be set before importing TensorFlow or any module that imports it.
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['ABSL_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'

# CUDA and OpenMP must be configured before importing JAX, TensorFlow, or Torch.
runtime_parser = argparse.ArgumentParser(add_help=False)
runtime_parser.add_argument('--config', type=str, default=None)
runtime_parser.add_argument('--omp-num-threads', type=int, default=None)
runtime_parser.add_argument('--cuda-visible-devices', type=str, default=None)
runtime_parser.add_argument('--backend', choices=['trajtok', 'waymax'], default=None)
runtime_args, _ = runtime_parser.parse_known_args()
if runtime_args.config:
    from src.rosettasim.eval.config import load_eval_config

    PIPELINE_CFG = load_eval_config(runtime_args.config)
else:
    PIPELINE_CFG = None

config_omp_threads = PIPELINE_CFG.backend.get('omp_num_threads', 1) if PIPELINE_CFG else 1
config_cuda_devices = (
    ','.join(str(device) for device in PIPELINE_CFG.backend.get('gpus', []))
    if PIPELINE_CFG
    else '0'
)
RUNTIME_OMP_THREADS = (
    runtime_args.omp_num_threads
    if runtime_args.omp_num_threads is not None
    else config_omp_threads
)
RUNTIME_CUDA_DEVICES = (
    runtime_args.cuda_visible_devices
    if runtime_args.cuda_visible_devices is not None
    else config_cuda_devices
)
os.environ['OMP_NUM_THREADS'] = str(RUNTIME_OMP_THREADS)
os.environ['CUDA_VISIBLE_DEVICES'] = RUNTIME_CUDA_DEVICES


RTE_BACKEND = runtime_args.backend or (
    PIPELINE_CFG.backend.name if PIPELINE_CFG else 'waymax'
)

REQUIRED_EVAL_ENV_VARS = (
    'PREPROCESSED_SD_LATENTS',
    'RTE_LOG_FEATURES_DIR',
    'RTE_VALIDATION_DATA_DIR',
    'SD_CKPT_PATH',
) + (('WAYMO_VALIDATION_TFRECORDS',) if RTE_BACKEND == 'waymax' else ())


RTE_CONFIG_TO_ENV = {
    'waymo_validation_tfrecords': 'WAYMO_VALIDATION_TFRECORDS',
    'sd_latents': 'PREPROCESSED_SD_LATENTS',
    'log_features_dir': 'RTE_LOG_FEATURES_DIR',
    'validation_data_dir': 'RTE_VALIDATION_DATA_DIR',
    'sd_ckpt_path': 'SD_CKPT_PATH',
}


def load_eval_paths() -> dict[str, str]:
    values = {}
    for config_name, env_name in RTE_CONFIG_TO_ENV.items():
        config_value = PIPELINE_CFG.backend.get(config_name, '') if PIPELINE_CFG else ''
        values[env_name] = config_value or os.environ.get(env_name, '')
    missing = [name for name in REQUIRED_EVAL_ENV_VARS if not values[name]]
    if missing:
        missing_names = ', '.join(missing)
        raise RuntimeError(
            f'Missing required RTE paths: {missing_names}. '
            'Set them in the eval YAML or source setup_env.sh.'
        )
    return {
        name: os.path.expanduser(value)
        for name, value in values.items()
    }


EVAL_ENV = load_eval_paths()
WAYMO_VALIDATION_TFRECORDS = EVAL_ENV['WAYMO_VALIDATION_TFRECORDS']
PREPROCESSED_SD_LATENTS = EVAL_ENV['PREPROCESSED_SD_LATENTS']
RTE_LOG_FEATURES_DIR = EVAL_ENV['RTE_LOG_FEATURES_DIR']
RTE_VALIDATION_DATA_DIR = EVAL_ENV['RTE_VALIDATION_DATA_DIR']
SD_CKPT_PATH = EVAL_ENV['SD_CKPT_PATH']

from tqdm import tqdm

if RTE_BACKEND == 'waymax':
    from src.rosettasim.third_party import require_waymax

    require_waymax()
    import jax
    import tensorflow as tf
    from waymax import dataloader
    from waymax.config import DataFormat, DatasetConfig

    jax.config.update("jax_default_device", jax.devices()[-1])
    # TensorFlow is only used for the Waymax input pipeline.
    tf.config.set_visible_devices([], 'GPU')
import pickle
from src.rosettasim.eval.rte.metrics import SimMetric, save_metrics_to_excel
from src.rosettasim.eval.rte.judge_rpc import receive_message, send_message
import time
from src.rosettasim.utils import CONSOLE
from src.rosettasim.eval.rte.latents import SCENARIO_DREAMER_ROOT, load_autoencoder
from src.rosettasim.eval.rte.features import MetricFeatures
from queue import Empty
from multiprocessing.connection import Listener, Client

class JudgeModelClient:
    """Remote judge client whose outputs stay on the local feature GPU."""
    def __init__(self, address, device, cfg_dataset):
        self.address = address
        self.device = device
        self.cfg_dataset = cfg_dataset
        self.is_remote = True
        self.model = self # Mock the structure judge_model.model.forward_encoder

    def forward_encoder(self, batch, **kwargs):
        request = {
            'kind': 'infer',
            'batch': batch.cpu(),
            'kwargs': kwargs,
        }
        response = None
        transport_error = None
        for attempt in range(1, 4):
            conn = None
            try:
                conn = Client(self.address)
                send_message(conn, request)
                response = receive_message(conn)
                break
            except (BrokenPipeError, ConnectionError, EOFError, OSError) as exc:
                transport_error = exc
                if attempt < 3:
                    time.sleep(0.2 * attempt)
            finally:
                if conn is not None:
                    conn.close()

        if response is None:
            raise RuntimeError(
                f'Judge server at {self.address} was unreachable after 3 attempts'
            ) from transport_error
        if not response.get('ok', False):
            raise RuntimeError(
                'Judge server failed while running forward_encoder:\n'
                f"{response.get('error', 'unknown server error')}"
            )

        res = response['result']
        return tuple(x.to(self.device) for x in res)


def run_judge_server_socket(address, device, cfg_path, ckpt_path):
    # This runs in a separate process
    import torch
    # Ensure correct device
    
    # Load model
    from src.rosettasim.eval.rte.latents import load_autoencoder
    
    judge_model = load_autoencoder(
        cfg_path=cfg_path,
        ckpt_path=ckpt_path,
        device=device
    )
    judge_model.eval()
    
    if isinstance(address, str) and os.path.exists(address):
        os.unlink(address)

    # Feature evaluation can run dozens of workers against each judge GPU.
    listener = Listener(address, backlog=128)
    
    while True:
        conn = listener.accept()
        try:
            msg = receive_message(conn)
            if msg.get('kind') == 'stop':
                break

            batch = msg['batch']
            kwargs = msg['kwargs']
            
            # Move to device
            batch_dev = batch.to(device)
            
            with torch.inference_mode():
                res = judge_model.model.forward_encoder(batch_dev, **kwargs)
                
            # Move result back to CPU
            res_cpu = tuple(x.cpu() for x in res)
            send_message(conn, {'ok': True, 'result': res_cpu})
            
        except Exception:
            import traceback
            error = traceback.format_exc()
            print(f"Judge Server Error:\n{error}")
            try:
                send_message(conn, {'ok': False, 'error': error})
            except (BrokenPipeError, ConnectionError, EOFError, OSError):
                pass
        finally:
            conn.close()
            
    listener.close()
    if isinstance(address, str) and os.path.exists(address):
        os.unlink(address)

max_num_objects = 128
conf = None
if RTE_BACKEND == 'waymax':
    conf = DatasetConfig(
        path=WAYMO_VALIDATION_TFRECORDS,
        max_num_rg_points=30000,
        data_format=DataFormat.TFRECORD,
        max_num_objects=max_num_objects,
        num_shards=16,
        deterministic=True,
        repeat=1,
    )

# Write a custom dataloader that loads scenario IDs.
def _preprocess(serialized: bytes) -> dict[str, tf.Tensor]:
  womd_features = dataloader.womd_utils.get_features_description(
      include_sdc_paths=conf.include_sdc_paths,
      max_num_rg_points=conf.max_num_rg_points,
      num_paths=conf.num_paths,
      num_points_per_path=conf.num_points_per_path,
  )
  womd_features['scenario/id'] = tf.io.FixedLenFeature([1], tf.string)

  deserialized = tf.io.parse_example(serialized, womd_features)
  parsed_id = deserialized.pop('scenario/id')
  deserialized['scenario/id'] = tf.io.decode_raw(parsed_id, tf.uint8)

  return dataloader.preprocess_womd_example(
      deserialized,
      aggregate_timesteps=conf.aggregate_timesteps,
      max_num_objects=conf.max_num_objects,
  )

def _postprocess(example: dict[str, tf.Tensor]):
  scenario = dataloader.simulator_state_from_womd_dict(example)
  scenario_id = example['scenario/id']
  return scenario_id, scenario

def decode_bytes(data_iter):
  for scenario_id, scenario in data_iter:
    scenario_id = scenario_id.tobytes().decode('utf-8')
    yield scenario_id, scenario

def collect_worker_results(_long_metrics:SimMetric):
    metrics_dict = {k: [] for k in _long_metrics.field_names}
    metrics_long_dict = {k: [] for k in _long_metrics.field_names}
    for k in _long_metrics.field_names:
        # float metrics
        if k not in ('distance_placement_likelihood', 'distance_removement_likelihood'):
            metrics_dict[k].append((getattr(_long_metrics, k),_long_metrics.scenario_counter))
        if k == 'distance_placement_likelihood':
            metrics_dict[k].append((getattr(_long_metrics, k),_long_metrics.placement_valid_scenario_counter))
        if k == 'distance_removement_likelihood':
            metrics_dict[k].append((getattr(_long_metrics, k),_long_metrics.removement_valid_scenario_counter))
        # long metrics
        if len(getattr(_long_metrics, f'{k}_long')) > 0:
            metrics_long_dict[k].append(getattr(_long_metrics, f'{k}_long'))
    return (metrics_dict, metrics_long_dict)




def worker_process(rank, world_size, scenario_id_subset, args, result_queue, progress_queue,
                   judge_obj_or_args, log_features=None):
    if args.backend == 'waymax':
        import jax
        import tensorflow as tf

        jax.config.update("jax_default_device", jax.devices()[-1])
        tf.config.set_visible_devices([], 'GPU')

    feature_device = (
        args.metric_devices[rank % len(args.metric_devices)]
        if args.backend == 'trajtok'
        else args.metric_device
    )

    # Setup Judge Model
    if judge_obj_or_args['type'] == 'api':
        judge_address = judge_obj_or_args['addresses'][
            rank % len(judge_obj_or_args['addresses'])
        ]
        # Create client
        judge_model = JudgeModelClient(
            address=judge_address,
            device=feature_device,
            cfg_dataset=judge_obj_or_args['cfg_dataset']
        )
    else:
        judge_model = judge_obj_or_args['model']

    # Metrics init
    _long_metrics = SimMetric(args.eval, 
                              judge_model=judge_model, 
                              judge_latent_path=PREPROCESSED_SD_LATENTS,
                              log_features_dir=RTE_LOG_FEATURES_DIR,
                              validation_data_dir=RTE_VALIDATION_DATA_DIR,
                              log_features=log_features,
                              shift=args.shift,
                              lw=args.lw,
                              top_k=args.top_k,
                              backend=args.backend,
                              feature_device=feature_device,
                              feature_chunk_size=args.trajtok_agent_chunk_size,
                              )
    
    count = 0
    if args.backend == 'waymax':
        data_iter = decode_bytes(
            dataloader.get_data_generator(conf, _preprocess, _postprocess)
        )
        target_ids = set(scenario_id_subset)
        scenario_iter = (
            (scenario_id, scenario)
            for scenario_id, scenario in data_iter
            if scenario_id in target_ids
        )
    else:
        scenario_iter = ((scenario_id, None) for scenario_id in scenario_id_subset)

    for scenario_id, scenario in scenario_iter:
        with open(os.path.join(args.path, f'{scenario_id}.pkl'), 'rb') as f:
            outputs = pickle.load(f)
        _long_metrics.update(outputs=outputs, scenario_tf=scenario)
        count += 1
        progress_queue.put(1)
        if count >= len(scenario_id_subset):
            break

    temp_path = os.path.join('/tmp', f'worker_result_{rank}_{os.getpid()}.pkl')
    with open(temp_path, 'wb') as f:
        pickle.dump(collect_worker_results(_long_metrics), f)
    result_queue.put(temp_path)


def worker_process_entry(*worker_args):
    rank = worker_args[0]
    result_queue = worker_args[4]
    try:
        worker_process(*worker_args)
    except BaseException:
        import traceback

        result_queue.put(('error', rank, traceback.format_exc()))
        raise


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--config', type=str, default=runtime_args.config)
    argparser.add_argument('--model', type=str, default=PIPELINE_CFG.model.name if PIPELINE_CFG else 'catk', help='which model to use')
    argparser.add_argument('--path', type=str, default=None, help='Path to rollout cache')
    argparser.add_argument('--output-path', type=str, default=None, help='Path for the metrics Excel file')
    argparser.add_argument('--devices', type=str, default=PIPELINE_CFG.backend.get('device', 'cuda:0') if PIPELINE_CFG else 'cuda:0', help='which device to use')
    argparser.add_argument('--metric-device', type=str, default=None, help='Legacy single device for TrajTok feature computation')
    argparser.add_argument('--metric-devices', nargs='+', default=(list(PIPELINE_CFG.backend.get('metric_devices', [])) or None) if PIPELINE_CFG else None, help='Devices used round-robin by TrajTok feature workers')
    argparser.add_argument('--trajtok-agent-chunk-size', type=int, default=PIPELINE_CFG.backend.get('agent_chunk_size', 16) if PIPELINE_CFG else 16, help='Evaluated-agent chunk size for TrajTok interaction features')
    argparser.add_argument('--trajtok-workers-per-gpu', type=int, default=PIPELINE_CFG.backend.get('workers_per_gpu', 1) if PIPELINE_CFG else 1, help='Concurrent TrajTok scenario workers per feature GPU')
    argparser.add_argument('--num_workers', '--num-workers', dest='num_workers', type=int, default=None, help='Waymax worker count or explicit override for TrajTok')
    argparser.add_argument('--hack', action='store_true')
    argparser.add_argument('--use_api', action='store_true', default=PIPELINE_CFG.backend.get('use_api', False) if PIPELINE_CFG else False, help='Use separate process for judge model')
    argparser.add_argument('--no-use-api', dest='use_api', action='store_false')
    argparser.add_argument('--judge_device', type=str, default=None, help='Legacy single device for the judge server')
    argparser.add_argument('--judge-devices', nargs='+', default=(list(PIPELINE_CFG.backend.get('judge_devices', [])) or None) if PIPELINE_CFG else None, help='Devices hosting independent judge servers')
    argparser.add_argument('--debug', action='store_true', default=PIPELINE_CFG.backend.get('debug', False) if PIPELINE_CFG else False, help='debug mode (no multiprocessing)')
    argparser.add_argument('--omp-num-threads', type=int, default=RUNTIME_OMP_THREADS)
    argparser.add_argument('--cuda-visible-devices', type=str, default=RUNTIME_CUDA_DEVICES)
    argparser.add_argument('--shift', type=int, default=PIPELINE_CFG.shift if PIPELINE_CFG else 5, help='Sliding-window stride in timesteps')
    argparser.add_argument('--lw', type=float, default=PIPELINE_CFG.lane_weight if PIPELINE_CFG else 0.25, help='Lane latent distance weight')
    argparser.add_argument('--top-k', type=int, default=PIPELINE_CFG.retrieval_k if PIPELINE_CFG else 10, help='Number of retrieved reference scenarios')
    argparser.add_argument('--backend', choices=['trajtok', 'waymax'], default=RTE_BACKEND)
    args = argparser.parse_args()
    '''
    Run `source setup_env.sh` from the project root before starting evaluation.
    '''

    args.eval = 'long'
    print(f"RTE path check passed: {', '.join(REQUIRED_EVAL_ENV_VARS)}")
    sd_cfg_path = str(SCENARIO_DREAMER_ROOT / 'cfgs')
    sd_ckpt_path = SD_CKPT_PATH
    if not os.path.isfile(sd_ckpt_path):
        raise FileNotFoundError(
            f'ScenarioDreamer checkpoint not found: {sd_ckpt_path}. '
            'Set SD_CKPT_PATH to the downloaded autoencoder checkpoint.'
        )
    
    mp.set_start_method('spawn', force=True)

    
    # Check args
    if args.use_api and args.judge_device is None:
        # Default to same device if not specified, or raise error?
        # User said "separate card", so usually implies we should pick one.
        # But let's default to args.devices if not set, though that defeats the purpose of separation usually.
        # Let's default to cuda:0 or whatever args.devices is.
        args.judge_device = args.devices

    if args.use_api:
        args.judge_devices = args.judge_devices or [args.judge_device]

    if args.metric_device is None:
        args.metric_device = args.devices

    if args.backend == 'trajtok':
        args.metric_devices = args.metric_devices or [args.metric_device]
        if args.trajtok_workers_per_gpu <= 0:
            raise ValueError('--trajtok-workers-per-gpu must be positive')
        if args.num_workers is None:
            args.num_workers = (
                len(args.metric_devices) * args.trajtok_workers_per_gpu
            )
        print(
            'TrajTok feature workers: '
            f'{args.num_workers} across {args.metric_devices} '
            f'({args.trajtok_workers_per_gpu} per GPU)'
        )
    elif args.num_workers is None:
        args.num_workers = PIPELINE_CFG.backend.get('num_workers', 1) if PIPELINE_CFG else 1


    if not args.path:
        raise ValueError('--path is required')
    scenario_id_list = [
        Path(filename).stem
        for filename in os.listdir(args.path)
        if filename.endswith('.pkl')
    ]
    
    total_scenarios = len(scenario_id_list)
    print(f"Total scenarios to process: {total_scenarios}")

    # Prepare logic for Judge Model (API vs Shared Memory)
    if args.use_api:
        print(
            'Using API mode for Judge Model on '
            f'{args.judge_devices}'
        )
        
        # 1. Load config only to get cfg_dataset (or load dummy CPU model to extract it)
        # We need cfg_dataset to pass to JudgeModelAPI
        tmp_model = load_autoencoder(
            cfg_path=sd_cfg_path,
            ckpt_path=sd_ckpt_path,
            device='cpu'
        )
        cfg_dataset = tmp_model.cfg_dataset
        del tmp_model
        
        # 2. Start one independent server per judge GPU.
        pid = os.getpid()
        socket_addresses = []
        judge_servers = []
        for server_index, judge_device in enumerate(args.judge_devices):
            socket_address = f'/tmp/judge_socket_{pid}_{server_index}'
            judge_server = mp.Process(target=run_judge_server_socket, args=(
                socket_address,
                judge_device,
                sd_cfg_path,
                sd_ckpt_path,
            ))
            judge_server.start()
            socket_addresses.append(socket_address)
            judge_servers.append(judge_server)
        
        # Wait a bit for server to start
        time.sleep(5) 
        
        judge_obj_or_args = {
            'type': 'api',
            'addresses': socket_addresses,
            'cfg_dataset': cfg_dataset
        }

    else:
        print("Using Shared Memory mode for Judge Model")
        # Load judge model in main process to share memory
        judge_model = load_autoencoder(
            cfg_path=sd_cfg_path,
            ckpt_path=sd_ckpt_path,
            device=args.devices
        )
        judge_model.eval()
        judge_model.share_memory()
        
        judge_obj_or_args = {
            'type': 'direct',
            'model': judge_model
        }
    # total_scenarios = 10
    # Split work
    chunk_size = (total_scenarios + args.num_workers - 1) // args.num_workers
    chunks = [scenario_id_list[i:i + chunk_size] for i in range(0, total_scenarios, chunk_size)]
    
    result_queue = mp.Queue()
    progress_queue = mp.Queue()

    processes = []
    log_features_path = os.path.join(RTE_LOG_FEATURES_DIR, 'total_features.pkl')
    if not os.path.exists(log_features_path):
        CONSOLE.log('[on yellow] Log features does not exist, loading now ... [/]')
        raise FileNotFoundError(f"Log features file not found at {log_features_path}. Please generate it before running evaluation.")
    else:
        log_features = MetricFeatures.from_file(log_features_path)
        CONSOLE.log(f'Loaded log features from {log_features_path}')

    if args.debug:
        print("Running in debug mode (single process)...")
        chunk = scenario_id_list[:total_scenarios]  # Use all scenarios in debug mode
        worker_process(0, 1, chunk, args, result_queue, progress_queue,
                       judge_obj_or_args, log_features)
    else:
        for rank, chunk in enumerate(chunks):
            p = mp.Process(
                target=worker_process_entry,
                args=(rank, args.num_workers, chunk, args, result_queue, progress_queue,
                      judge_obj_or_args, log_features),
            )
            p.start()
            processes.append(p)
        
    # Aggregate results
    gathered_states = []
    worker_error = None
    num_processes = 1 if args.debug else len(processes)
    with tqdm(total=total_scenarios) as pbar:
        while len(gathered_states) < num_processes and worker_error is None:
            # Check progress
            try:
                while True:
                    progress_queue.get_nowait()
                    pbar.update(1)
            except Empty:
                pass
            
            # Check results
            try:
                result = result_queue.get_nowait()
                if isinstance(result, tuple) and result[0] == 'error':
                    _, rank, traceback_text = result
                    worker_error = f'RTE worker {rank} failed:\n{traceback_text}'
                    continue
                res_path = result
                with open(res_path, 'rb') as f:
                    res = pickle.load(f)
                if os.path.exists(res_path):
                    os.remove(res_path)
                gathered_states.append(res)
            except Empty:
                failed = [
                    (rank, process.exitcode)
                    for rank, process in enumerate(processes)
                    if process.exitcode not in (None, 0)
                ]
                if failed:
                    worker_error = f'RTE workers exited without results: {failed}'
                    continue
                time.sleep(0.1)

    if worker_error is not None:
        for process in processes:
            if process.is_alive():
                process.terminate()
    for p in processes:
        p.join()

    if args.use_api:
        print("Stopping Judge Server...")
        for socket_address in socket_addresses:
            try:
                conn = Client(socket_address)
                send_message(conn, {'kind': 'stop'})
                conn.close()
            except Exception:
                pass
        for judge_server in judge_servers:
            judge_server.join()

    if worker_error is not None:
        raise RuntimeError(worker_error)
        
    print("All workers finished. Aggregating results...")
    
    # Initialize a dummy metric for aggregation
    # We can reuse the judge_model loaded in main process since it's already there and on correct device
    # But for SimMetric we might want to put it on CPU? 
    # Actually metrics aggregation usually happens on CPU to save GPU memory.
    # So we move judge_model to CPU or use the dummy CPU one if we don't want to move the main one.
    # Since we have the model in memory, let's just use a dummy one or move it.
    
    # Existing code used dummy CPU loader:
    judge_model_dummy = load_autoencoder(
        cfg_path=sd_cfg_path,
        ckpt_path=sd_ckpt_path,
        device='cpu' 
    )
    final_metric = SimMetric(args.eval, 
                              judge_model=judge_model_dummy, 
                              judge_latent_path=PREPROCESSED_SD_LATENTS,
                              log_features_dir=RTE_LOG_FEATURES_DIR,
                              validation_data_dir=RTE_VALIDATION_DATA_DIR,
                              compute_on_cpu=True,
                              shift=args.shift,
                              lw=args.lw,
                              top_k=args.top_k,
                              backend=args.backend,
                              feature_device='cpu',
                              feature_chunk_size=args.trajtok_agent_chunk_size) # Ensure computation happens on CPU
    
    # Manually aggregate states
    # SimMetric states: sum/mean tensors and list buffers
    # We need to look at what SimMetric.add_state registered.
    # Base on code read:
    # field_names -> sum (tensor)
    # field_names + '_long' -> cat (list)
    # placement_valid_scenario_counter -> sum
    # removement_valid_scenario_counter -> sum
    # scenario_counter -> sum

    # Helper to merge
    for sd in gathered_states:
        metrics_dict, metrics_long_dict = sd
        for k in final_metric.field_names:
            # float metrics
            if k not in ('distance_placement_likelihood', 'distance_removement_likelihood'):
                val, cnt = metrics_dict[k][0]
                existing = getattr(final_metric, k)
                setattr(final_metric, k, existing + val)
            if k == 'distance_placement_likelihood':
                val, cnt = metrics_dict[k][0]
                existing = getattr(final_metric, k)
                setattr(final_metric, k, existing + val)
                final_metric.placement_valid_scenario_counter += cnt
            if k == 'distance_removement_likelihood':
                val, cnt = metrics_dict[k][0]
                existing = getattr(final_metric, k)
                setattr(final_metric, k, existing + val)
                final_metric.removement_valid_scenario_counter += cnt
            # long metrics
            if len(metrics_long_dict[k]) > 0:
                existing_list = getattr(final_metric, f'{k}_long')
                for lst in metrics_long_dict[k]:
                    existing_list.extend(lst)
                setattr(final_metric, f'{k}_long', existing_list)
        # only update scenario counter once per state
        final_metric.scenario_counter += sd[0][final_metric.field_names[0]][0][1]  # any field's count works
    print("Computing final metrics...")
    results = final_metric.compute()
    output_path = args.output_path or f'long_term_retrival_logs/rebuttal/{args.model}_{total_scenarios}_metrics_output.xlsx'
    save_metrics_to_excel(results, output_path)
    print("Done.")
