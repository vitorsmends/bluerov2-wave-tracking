"""Single public entry point. Subcommands load only their own dependencies."""
import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from pathlib import Path
import sys
import yaml

from .configuration import resolve, read_yaml, evaluation_plan
from .artifacts import create_run, write_yaml, update_manifest


@contextmanager
def log_to(path):
    class Tee:
        def __init__(self, stream, log):self.stream,self.log=stream,log
        def write(self,value):self.log.write(value);self.log.flush();return self.stream.write(value)
        def flush(self):self.stream.flush();self.log.flush()
    with Path(path).open('w') as log:
        with redirect_stdout(Tee(sys.stdout,log)), redirect_stderr(Tee(sys.stderr,log)):
            yield


def evaluate(args):
    requested,config=resolve(args.config)
    plan=evaluation_plan(config)
    print(yaml.safe_dump(plan,sort_keys=False))
    if plan['mode'] != 'trajectory_suite':
        raise ValueError('Use an article trajectory-suite configuration from inputs/.')
    if not plan['runs']:
        raise ValueError('Evaluation has no enabled controllers/cases/scenarios.')
    for c in config.get('controllers',[]):
        if c.get('enabled',True) and c['name']=='ppo':
            for key in ['model_path','vecnormalize_path']:
                path=c.get('params',{}).get(key)
                if not path or not Path(path).is_file():raise FileNotFoundError(f'Explicit PPO {key} is missing: {path}')
    run=create_run('evaluation',requested,config,args.output)
    write_yaml(run/'plan.yaml',plan)
    try:
        with log_to(run/'logs/evaluation.log'):
            from .evaluation.runner import ExperimentRunner
            config['output'] = {'directory_template': str(run/'data'/'{scenario}')}
            write_yaml(run/'config.resolved.yaml', config)
            runner = ExperimentRunner(config)
            runner.run()
            write_yaml(run/'logs/episodes.yaml', runner.records)
        update_manifest(run,status='completed')
    except BaseException as error:
        update_manifest(run,status='failed',error=str(error));raise
    print(f'Run: {run}')


def train(args):
    requested,config=resolve(args.config)
    seeds=args.seeds or [config.get('training',{}).get('seed')]
    if args.device is not None:
        config.setdefault('training', {})['device'] = args.device
    if len(set(seeds))!=len(seeds) or any(seed is not None and seed<0 for seed in seeds):raise ValueError('Seeds must be unique and non-negative.')
    if config.get('training', {}).get('task') != 'trajectory_curriculum':
        raise ValueError('Use the article curriculum in inputs/training.yaml.')
    from .training.mastery import CurriculumEarlyStopped
    from .training.trajectory_curriculum import train_trajectory_curriculum

    for seed in seeds:
        config['training']['seed']=seed
        output=Path(args.output)/f'seed_{seed}' if args.output and len(seeds)>1 else args.output
        run=create_run('training',requested,config,output)
        config['paths']['tensorboard_log']=str(run/'logs/tensorboard')
        config['paths']['model_dir']=str(run/'models')
        write_yaml(run/'config.resolved.yaml',config)
        try:
            with log_to(run/'logs/training.log'):
                training_result = train_trajectory_curriculum(config)
            manifests=list((run/'models').glob('*_config.yaml'))
            if manifests:
                effective=read_yaml(manifests[0])
                write_yaml(run/'config.resolved.yaml',effective['config'])
            update_manifest(run,status=(training_result or {}).get('status', 'completed'),
                            training_seed=seed)
        except CurriculumEarlyStopped as error:
            update_manifest(run,status='early_stopped',reason=str(error),training_seed=seed)
            print(f'Early stopping: {error}')
        except KeyboardInterrupt:
            update_manifest(run,status='interrupted',training_seed=seed)
            raise
        except BaseException as error:
            update_manifest(run,status='failed',error=str(error));raise
        print(f'Run: {run}')


def main(argv=None):
    parser=argparse.ArgumentParser(prog='bluerov',description='Run the BlueROV2 article experiments.')
    commands=parser.add_subparsers(dest='command',required=True)
    for name in ['train','evaluate','inspect']:
        p=commands.add_parser(name)
        p.add_argument('--config',required=True,type=Path)
        if name!='inspect':p.add_argument('--output',type=Path,help='Exclusive run directory; defaults to runs/<kind>/<timestamp>.')
        if name=='train':
            p.add_argument('--seeds',type=int,nargs='+')
            p.add_argument('--device', choices=['auto', 'cpu', 'cuda'])
    args=parser.parse_args(argv)
    try:
        if args.command=='train':train(args)
        elif args.command=='evaluate':evaluate(args)
        else:
            _, config = resolve(args.config)
            plan = evaluation_plan(config) if 'experiment' in config else config
            print(yaml.safe_dump(plan, sort_keys=False))
    except (ValueError,FileNotFoundError,FileExistsError,RuntimeError) as error:
        parser.exit(2,f'Error: {error}\n')

if __name__=='__main__':main()
