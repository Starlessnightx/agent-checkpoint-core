from copy import deepcopy

from minisweagent.models.litellm_model import LitellmModel


def test_tool_images_preserve_trajectory_and_tool_results():
    messages = [
        {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'call1', 'type': 'function', 'function': {'name': 'bash', 'arguments': '{}'}}]},
        {'role': 'tool', 'tool_call_id': 'call1', 'content': [
            {'type': 'text', 'text': 'output'}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}], 'extra': {'raw_output': 'original'}},
    ]
    original = deepcopy(messages)
    prepared = LitellmModel(model_name='openai/test', tool_images_as_user=True)._prepare_messages_for_api(messages)
    assert messages == original
    assert prepared[1] == {'role': 'tool', 'tool_call_id': 'call1', 'content': [{'type': 'text', 'text': 'output'}]}
    assert prepared[2] == {'role': 'user', 'content': [original[1]['content'][1]]}
    assert LitellmModel(model_name='openai/test')._prepare_messages_for_api(messages)[1]['content'] == original[1]['content']


def test_images_follow_all_tool_results_before_next_turn():
    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}
    messages = [
        {'role': 'tool', 'tool_call_id': 'first', 'content': [image]},
        {'role': 'tool', 'tool_call_id': 'second', 'content': [image]},
        {'role': 'assistant', 'content': 'Continue'},
    ]
    prepared = LitellmModel(model_name='openai/test', tool_images_as_user=True)._prepare_messages_for_api(messages)
    assert [message['role'] for message in prepared] == ['tool', 'tool', 'user', 'assistant']
    assert prepared[0]['tool_call_id'] == 'first' and prepared[1]['tool_call_id'] == 'second'
    assert prepared[2]['content'] == [image, image]
