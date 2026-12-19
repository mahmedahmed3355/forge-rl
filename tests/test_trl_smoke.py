"""End-to-end smoke test of the real training stack on CPU (TRL + transformers + PEFT + Docker).

No GPU and no model download: a tiny Qwen3-architecture model and tokenizer are built locally, taught the
tool-call format with a quick full fine-tune, then:

* our HF policy + agent loop solve tasks in real containers,
* `run_sft` (LoRA) and `merge_adapter` run,
* TRL's GRPOTrainer drives `TerminalEnv` (tool calls in Docker, rewards from tests/test.sh).

Run with: pytest -m slow tests/test_trl_smoke.py   (well under a minute on a laptop CPU)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # everything is local; never call the Hub

from forge_rl.env.docker import docker_available

trl = pytest.importorskip("trl")
torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.slow, pytest.mark.docker,
              pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")]

SOLUTIONS = {
    "Hello, World!": ["echo 'Hello, World!' > /app/hello.txt"],
    "ERROR": ["awk '$2 == \"ERROR\"' server.log | wc -l > answer.txt"],
}


def _tiny_model(directory: Path) -> Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    from forge_rl.agent.tools import SYSTEM_PROMPT, tool_schema

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>",
                "<tool_response>", "</tool_response>", "<think>", "</think>"]
    corpus = [SYSTEM_PROMPT, json.dumps(tool_schema()), "exit_code: 0\n(no output)", "Done."]
    corpus += [json.dumps({"name": "run_command", "arguments": {"command": c}}) for v in SOLUTIONS.values() for c in v]
    corpus *= 20
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=800, special_tokens=specials,
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   additional_special_tokens=specials[1:])
    fast.chat_template = (Path(trl.__file__).parent / "chat_templates" / "qwen2_5.jinja").read_text()
    fast.save_pretrained(directory)
    config = Qwen3Config(vocab_size=len(fast), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                         eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id, tie_word_embeddings=True)
    Qwen3ForCausalLM(config).save_pretrained(directory)
    return directory


def test_training_stack_end_to_end(tmp_path, monkeypatch):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    from forge_rl.agent.loop import run_episodes
    from forge_rl.agent.policies import HFPolicy
    from forge_rl.config import load_config
    from forge_rl.env.docker import ImageCache
    from forge_rl.tasks.loader import load_split
    from forge_rl.train.grpo import train_grpo
    from forge_rl.train.sft import merge_adapter, run_sft, select_examples, to_sft_rows

    from .helpers import ScriptedPolicy, make_project

    project = make_project(tmp_path / "project", {"train": ["hello-file", "count-errors"], "test": []})
    cfg = load_config(project, {
        "agent": {"max_turns": 2, "temperature": 0.8},
        "warmup": {"epochs": 1, "max_length": 2048, "gradient_accumulation_steps": 1},
        "train": {"max_steps": 2, "num_generations": 2, "prompts_per_step": 1, "micro_batch_size": 2,
                  "max_completion_length": 768, "use_vllm": False, "gradient_checkpointing": False,
                  "lora": {"enabled": False}, "learning_rate": 1e-4, "save_steps": 1}})
    tasks, _ = load_split(cfg.train_dir, "train")
    images = ImageCache()

    # Demonstrations from a scripted "teacher" in real containers.
    demos = run_episodes([(t, 0) for t in tasks], ScriptedPolicy(SOLUTIONS), cfg, images=images)
    assert all(t.reward == 1.0 for t in demos)
    rows = to_sft_rows(select_examples(demos), {})

    # Teach the random tiny model the tool-call format (full fine-tune: LoRA cannot move a random model far).
    base = _tiny_model(tmp_path / "tiny")
    args = SFTConfig(output_dir=str(tmp_path / "pre"), num_train_epochs=80, learning_rate=3e-3,
                     per_device_train_batch_size=1, max_length=2048, assistant_only_loss=True, logging_steps=20,
                     save_strategy="no", report_to="none", disable_tqdm=True, bf16=False)
    trainer = SFTTrainer(model=str(base), args=args, train_dataset=Dataset.from_list(rows))
    trainer.train()
    tuned = tmp_path / "tuned"
    trainer.save_model(str(tuned))
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(base).save_pretrained(tuned)

    # Our evaluation loop: HF generation -> tool-call parsing -> Docker -> tests.
    policy = HFPolicy(str(tuned), temperature=0.0, max_tokens=64, max_model_len=4096)
    results = run_episodes([(t, 0) for t in tasks], policy, cfg, images=images)
    assert [r.reward for r in results] == [1.0, 1.0], [(r.task_id, r.commands) for r in results]

    # forge-rl's warm-up path (LoRA SFT + merge) runs.
    adapter = run_sft(cfg, rows, str(tuned), tmp_path / "sft")
    merged = merge_adapter(str(tuned), adapter, tmp_path / "merged")
    assert (merged / "config.json").is_file()

    # TRL GRPO drives TerminalEnv: commands run in containers and tests produce the reward.
    final = train_grpo(cfg, tasks, str(tuned), tmp_path / "grpo", images=images)
    assert final.is_dir()
    rollouts = [json.loads(line) for line in (tmp_path / "grpo" / "rollouts.jsonl").read_text().splitlines()]
    assert len(rollouts) == 4
    assert any(r["commands"] for r in rollouts)
    assert any(r["reward"] == 1.0 for r in rollouts)

    # Every GRPO rollout was captured with its conversation, tokens and tool mask.
    from forge_rl.replay.store import TrajectoryStore
    store = TrajectoryStore(cfg.trajectory_store_dir)
    captured = store.load(store.query(sources=["grpo"], dedupe=False))
    store.close()
    assert len(captured) == 4
    for record in captured:
        assert record.completion_ids and len(record.tool_mask) == len(record.completion_ids)
        assert record.messages[0]["role"] == "system" and record.messages[-1]["role"] == "assistant"
        assert record.advantage is not None and record.policy_step is not None
    solved = [r for r in captured if r.success]
    assert solved and any(m.get("role") == "tool" for m in solved[0].messages)
    assert 0 in solved[0].tool_mask                       # tool output tokens are marked

    # A plugin agent (own prompt, a sandbox and a host plugin tool, reward shaping) trains through the same path.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "custom_agent"))
    plugin_cfg = load_config(project, {
        "agent": {"type": "forge_example_agent.agent:CarefulAgent", "max_turns": 2, "temperature": 0.8},
        "reward": {"shaping": ["forge_example_agent.rewards:fewer_turns"]},
        "replay": {"enabled": False},
        "train": {"max_steps": 1, "num_generations": 2, "prompts_per_step": 1, "micro_batch_size": 2,
                  "max_completion_length": 512, "use_vllm": False, "gradient_checkpointing": False,
                  "lora": {"enabled": False}, "save_steps": 1, "curriculum": "learnability"}})
    final = train_grpo(plugin_cfg, tasks[:1], str(tuned), tmp_path / "grpo-plugin", images=images)
    assert final.is_dir()
    rollouts = [json.loads(line) for line in (tmp_path / "grpo-plugin" / "rollouts.jsonl").read_text().splitlines()]
    assert len(rollouts) == 2 and all(0.0 <= r["reward"] <= 1.0 for r in rollouts)
    curriculum = [json.loads(line) for line in (tmp_path / "grpo-plugin" / "curriculum.jsonl").read_text().splitlines()]
    assert curriculum and curriculum[-1]["results"] == 2           # both rollouts reached the sampler's statistics

    # Offline learning from the trajectory store: teacher attempts -> SFT, successes vs failures -> DPO.
    from forge_rl.learn import collect, learn_dpo, learn_sft
    learn_cfg = load_config(project, {"warmup": {"epochs": 1, "max_length": 2048, "gradient_accumulation_steps": 1},
                                      "learn": {"dpo_max_length": 2048, "dpo_epochs": 1},
                                      "train": {"lora": {"r": 8, "alpha": 16}}})
    collect(learn_cfg, ScriptedPolicy(SOLUTIONS, name="teacher"), tasks, attempts=1, source="teacher", images=images)
    collect(learn_cfg, ScriptedPolicy({"ERROR": ["ls"], "Hello": ["ls"]}, name="weak"), tasks, attempts=1,
            source="self", images=images)
    sft = learn_sft(learn_cfg, str(tuned), tmp_path / "learn-sft")
    assert (Path(sft["adapter"]) / "adapter_config.json").is_file() and sft["examples"] >= 2     # teacher + successful GRPO rollouts
    dpo = learn_dpo(learn_cfg, str(tuned), tmp_path / "learn-dpo", merge=True)
    assert (Path(dpo["adapter"]) / "adapter_config.json").is_file() and dpo["examples"] >= 1
    assert (Path(dpo["merged"]) / "config.json").is_file()
    history = json.loads((tmp_path / "learn-dpo" / "log_history.json").read_text())
    assert any("loss" in entry for entry in history)
