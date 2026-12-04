"""Validate a stationkeeping warm start with an explicit yaw-only reward change."""
from copy import deepcopy
from pathlib import Path
import hashlib
import math
from ..configuration import read_yaml


def source_pair(config):
    settings=config['finetuning'];run=Path(settings['source_run'])
    old=read_yaml(run/'config.resolved.yaml');suffix=settings.get('checkpoint_suffix','')
    model=run/'models'/(old['paths']['model_name']+suffix+'.zip')
    normalizer=run/'models'/(Path(old['paths']['vecnormalize_name']).stem+suffix+'.pkl')
    for p in [model,normalizer]:
        if not p.is_file():raise FileNotFoundError(p)
    overrides = settings.get('optimizer_overrides', {})
    allowed = {'learning_rate', 'target_kl'}
    if set(overrides) - allowed:
        raise ValueError('Stationkeeping optimizer overrides support learning_rate and target_kl only.')
    expected_ppo = deepcopy(old['ppo'])
    for key, value in overrides.items():
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'Invalid positive optimizer override: {key}')
        expected_ppo[key] = value
    if expected_ppo != config['ppo'] or old['vecnormalize'] != config['vecnormalize']:
        raise ValueError('PPO changes must match explicit optimizer overrides; normalization is preserved.')
    before,after=deepcopy(old['environment']),deepcopy(config['environment'])
    before['config']['reward']['weights'].pop('yaw',None)
    after['config']['reward']['weights'].pop('yaw',None)
    if before!=after:raise ValueError('Only the yaw reward weight may change in the stationkeeping environment.')
    if config['environment'].get('observation_adapter')!='stationkeeping':
        raise ValueError('Stationkeeping observation contract is required.')
    for stage in config['curriculum']:
        if stage['mechanics_model']!='corrected':raise ValueError('Fine-tuning must use the target mechanics.')
    return dict(model=str(model),normalizer=str(normalizer),source_run=str(run),
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [model,normalizer,run/'config.resolved.yaml']})
