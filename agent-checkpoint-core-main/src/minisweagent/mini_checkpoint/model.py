"""Complete-message HTTP model; credential is injected from the host environment only."""
import os

import litellm
import requests

from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


class HTTPChatModel(LitellmModel):
    def _query(self, messages: list[dict], **kwargs):
        options = dict(self.config.model_kwargs)
        endpoint = options.pop('api_base')
        key_variable = options.pop('api_key_env', 'MODEL_API_KEY')
        timeout = options.pop('timeout', 180)
        response = requests.post(endpoint.rstrip('/') + '/chat/completions',
                                 headers={'Authorization': 'Bearer ' + os.environ[key_variable]},
                                 json={'model': self.config.model_name, 'messages': messages, 'tools': [BASH_TOOL], **options},
                                 timeout=timeout)
        if not response.ok:
            raise RuntimeError(f'Model endpoint returned HTTP {response.status_code}')
        return litellm.ModelResponse(**response.json())
