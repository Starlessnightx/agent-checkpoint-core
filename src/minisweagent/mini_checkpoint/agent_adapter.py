"""Pure JSON adapter; no checkpoint-selected Python imports or global billing mutation."""
import hashlib
import math
import os
import re
import time
import importlib.metadata
import inspect
from pathlib import Path

from minisweagent import __version__
from minisweagent.agents.default import DefaultAgent
from minisweagent.mini_checkpoint.storage import canonical, digest

SECRET = re.compile(r'(^|_)(api_key|secret|password|authorization|access_token|refresh_token|credential)(_|$)', re.I)


def type_name(value: object) -> str:
    return type(value).__module__ + '.' + type(value).__qualname__


def sanitized(value: object) -> object:
    if isinstance(value, dict):
        return {k: sanitized(v) for k, v in value.items() if k == 'api_key_env' or not SECRET.search(k)}
    if isinstance(value, list):
        return [sanitized(v) for v in value]
    return value


def secrets_for(agent: DefaultAgent) -> list[bytes]:
    values = [v for k, v in os.environ.items() if SECRET.search(k) and len(v) >= 8]
    def collect(value: object) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                if k != 'api_key_env' and SECRET.search(k) and isinstance(v, str) and len(v) >= 8:
                    values.append(v)
                else:
                    collect(v)
        elif isinstance(value, list):
            for v in value:
                collect(v)
    collect(agent.model.config.model_dump(mode='json'))
    return [v.encode() for v in set(values)]


def revision() -> dict:
    root = Path(__file__).resolve().parents[1]
    files = [root / 'agents/default.py', root / 'environments/docker.py', *sorted((root / 'mini_checkpoint').glob('*.py'))]
    source = {'source_patch_sha256': value} if (value := os.getenv('MINI_HARNESS_SOURCE_SHA256')) else {}
    return source | {'mini_version': __version__, 'upstream_sha': '04d809ceab9df28f9adaed044884180159172930',
            'dependencies': {name: importlib.metadata.version(name) for name in ('pydantic', 'jinja2', 'litellm', 'requests')},
            'adapter_sha256': digest({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})}


def model_state(model: object) -> dict:
    name = type_name(model)
    allowed = {
        'minisweagent.models.litellm_model.LitellmModel',
        'minisweagent.models.litellm_textbased_model.LitellmTextbasedModel',
        'minisweagent.models.test_models.DeterministicModel',
        'minisweagent.mini_checkpoint.model.HTTPChatModel',
    }
    if name not in allowed:
        raise ValueError('Model has no registered checkpoint capability: ' + name)
    config = model.config.model_dump(mode='json')
    kwargs = config.get('model_kwargs', {})
    if any(k in kwargs for k in ('previous_response_id', 'thread_id', 'conversation', 'store')):
        raise ValueError('Provider-side conversation state is unsupported')
    return {'type': name, 'config': sanitized(config), 'capability': 'complete-messages-v1',
            'cursor': getattr(model, 'current_index', None),
            'source_sha256': hashlib.sha256(Path(inspect.getfile(type(model))).read_bytes()).hexdigest()}


def effective_config(agent: DefaultAgent) -> dict:
    config = agent.config.model_dump(mode='json')
    for key in ('output_path', 'checkpoint_dir'):
        config.pop(key, None)
    env = agent.env.config.model_dump(mode='json')
    env.pop('image', None)
    return {'agent': config, 'model': model_state(agent.model) | {'cursor': None}, 'environment': sanitized(env)}


def freeze(agent: DefaultAgent, boundary: str, steps: int, elapsed: float) -> dict:
    if type(agent) is not DefaultAgent:
        raise ValueError('Only exact DefaultAgent is supported')
    state = {'schema': 'mini-checkpoint-v1', 'boundary': boundary, 'messages': agent.messages,
             'extra_template_vars': agent.extra_template_vars, 'n_calls': agent.n_calls, 'cost': agent.cost,
             'n_consecutive_format_errors': agent.n_consecutive_format_errors, 'elapsed_seconds': elapsed,
             'completed_steps': steps, 'next_decision_cursor': agent.n_calls,
             'next_event_sequence': len(agent.messages), 'terminal': boundary == 'terminal',
             'submission': agent.messages[-1].get('extra', {}).get('submission', '') if agent.messages else '',
             'config': effective_config(agent), 'model_state': model_state(agent.model), 'revision': revision(),
             'budget_policy': 'inherited-task-consumption; exclude-downtime-and-checkpoint-overhead; process-global-stats-new-calls-only'}
    raw = canonical(state)
    if any(s in raw for s in secrets_for(agent)):
        raise ValueError('Credential detected in agent state')
    return state


def validate(state: dict) -> None:
    if state.get('schema') != 'mini-checkpoint-v1' or state.get('boundary') not in ('initial', 'after_step', 'terminal'):
        raise ValueError('Unsupported state schema or boundary')
    if not isinstance(state.get('messages'), list) or len(state['messages']) < 2:
        raise ValueError('Invalid message history')
    for field in ('n_calls', 'n_consecutive_format_errors', 'completed_steps', 'next_event_sequence'):
        if type(state.get(field)) is not int or state[field] < 0:
            raise ValueError('Invalid counter: ' + field)
    for field in ('cost', 'elapsed_seconds'):
        if not isinstance(state.get(field), (float, int)) or not math.isfinite(state[field]) or state[field] < 0:
            raise ValueError('Invalid budget: ' + field)
    if state['next_event_sequence'] != len(state['messages']) or state['next_decision_cursor'] != state['n_calls']:
        raise ValueError('Invalid decision/event cursor')
    if (state['messages'][-1].get('role') == 'exit') != state['terminal']:
        raise ValueError('Exit marker/terminal mismatch')
    if state['terminal'] != (state['boundary'] == 'terminal'):
        raise ValueError('Terminal state mismatch')


def restore(agent: DefaultAgent, state: dict, intervention: dict | None = None) -> None:
    validate(state)
    if state['terminal']:
        raise ValueError('Terminal nodes are inspect-only')
    actual = {'config': effective_config(agent), 'revision': revision()}
    expected = {k: state[k] for k in actual}
    changes = {k: {'before': expected[k], 'after': actual[k]} for k in actual if actual[k] != expected[k]}
    if changes and (not intervention or intervention.get('changes') != changes):
        raise ValueError('Configuration/code drift; supply an exact recorded intervention')
    for key in ('messages', 'extra_template_vars', 'n_calls', 'cost', 'n_consecutive_format_errors'):
        setattr(agent, key, state[key])
    agent._at_decision_boundary = True
    agent._completed_steps = state['completed_steps']
    agent._start_time = time.time() - state['elapsed_seconds']
    if state['model_state']['cursor'] is not None:
        agent.model.current_index = state['model_state']['cursor']
