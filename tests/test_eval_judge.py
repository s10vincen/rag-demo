import pytest
from evals.judge import parse_judge_result

def test_parse_plain_json():
    result = parse_judge_result('{"correctness":2,"groundedness":1,"citation_quality":0}')
    assert result["correctness"] == 2
    assert result["groundedness"] == 1
    assert result["citation_quality"] == 0

def test_parse_fenced_json():
    result = parse_judge_result('```json
{"correctness":2,"groundedness":2,"citation_quality":1}
```')
    assert result["citation_quality"] == 1

@pytest.mark.parametrize("payload", ["not json", "[]",
    '{"correctness":3,"groundedness":2,"citation_quality":1}',
    '{"correctness":true,"groundedness":2,"citation_quality":1}',
    '{"correctness":2,"groundedness":2,"citation_quality":2}'])
def test_reject_invalid_judge_payload(payload):
    with pytest.raises(ValueError):
        parse_judge_result(payload)
