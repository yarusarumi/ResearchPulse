"""In-process HTTP responses for offline model tests."""
import json

import httpx

from neuroei.config import LLMConfig
from neuroei.llm import FlashClient


def replay_client(store, respond, *, calls):
    def send(req):
        assert req.method == 'POST' and req.url == 'https://api.deepseek.com/chat/completions'
        assert req.headers['Authorization'] == 'Bearer offline'
        body = json.loads(req.content)
        assert body['response_format'] == {'type': 'json_object'}
        system, user = body['messages']
        assert (system['role'], user['role']) == ('system', 'user')
        response = respond(system['content'], json.loads(user['content']))
        if isinstance(response, httpx.Response):
            return response
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
            'message': {'content': json.dumps(response)}}]})

    config = LLMConfig(request_attempts=1, schema_repair_attempts=0, max_calls_per_run=calls)
    return FlashClient(config, store, 'offline', transport=httpx.MockTransport(send),
                       key_provider=lambda: 'offline')
