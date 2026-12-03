"""LLM 接入层测试：ScriptedLLM 与 OpenAI 兼容客户端。"""
import json

from pa.llm import OpenAICompatClient, ScriptedLLM


def test_scripted_phase_queues():
    llm = ScriptedLLM(plan=[{"steps": [{"goal": "a"}]}],
                      act=[{"tool": "t", "arguments": {}}],
                      final=[{"answer": "42"}])
    plan = json.loads(llm.chat([], phase="plan").content)
    act = json.loads(llm.chat([], phase="act").content)
    final = json.loads(llm.chat([], phase="final").content)
    assert plan["steps"][0]["goal"] == "a"
    assert act["tool"] == "t"
    assert final["answer"] == "42"
    assert llm.calls == ["plan", "act", "final"]


def test_scripted_exhausted_fallback():
    llm = ScriptedLLM()
    plan = json.loads(llm.chat([], phase="plan").content)
    final = json.loads(llm.chat([], phase="final").content)
    assert plan == {"steps": []}
    assert "answer" in final


def test_openai_request_build():
    client = OpenAICompatClient(api_key="sk-test", base_url="https://example.com/v1/",
                                model="test-model")
    req = client.build_request([{"role": "user", "content": "hi"}],
                               [{"type": "function", "function": {"name": "t"}}])
    assert req.full_url == "https://example.com/v1/chat/completions"
    assert req.get_header("Authorization") == "Bearer sk-test"
    payload = json.loads(req.data)
    assert payload["model"] == "test-model"
    assert payload["tools"][0]["function"]["name"] == "t"


def test_openai_response_parse():
    body = {"choices": [{"message": {
        "content": "思考中",
        "tool_calls": [{"function": {"name": "calculator",
                                     "arguments": "{\"expression\": \"1+1\"}"}}],
    }}]}
    resp = OpenAICompatClient._parse(body)
    assert resp.content == "思考中"
    assert resp.tool_calls == [{"name": "calculator", "arguments": {"expression": "1+1"}}]


def test_openai_parse_bad_arguments():
    body = {"choices": [{"message": {"content": "", "tool_calls": [
        {"function": {"name": "t", "arguments": "不是json"}}]}}]}
    resp = OpenAICompatClient._parse(body)
    assert resp.tool_calls[0]["arguments"] == {}