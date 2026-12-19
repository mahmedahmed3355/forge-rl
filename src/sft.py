"""Optional SFT warm-up: teach the base model the format using oracle solutions.

Run this BEFORE RL so the model starts from sensible behaviour.
"""


def run_sft(config: dict):
    """Fine-tune on (instruction -> oracle solution) pairs.

    TODO (you):
      - load_tasks(train); for each, run its oracle_cmd to get the correct answer
      - build a dataset of {prompt: instruction, completion: oracle_answer}
      - SFTTrainer (trl) + LoRA -> save adapter to outputs/sft
    """
    raise NotImplementedError
