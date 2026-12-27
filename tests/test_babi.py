from pathlib import Path

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks._yaml_loader import load_yaml


BABI_CONFIG = Path(__file__).parents[1] / "lm_eval" / "tasks" / "babi" / "babi.yaml"

DOC = {
    "passage": "John travelled to the hallway.\n",
    "question": "Where is John?",
    "answer": "hallway",
    "task": 1,
}


@pytest.fixture(scope="module")
def babi_task():
    config = load_yaml(BABI_CONFIG)
    config.pop("dataset_path")
    config.pop("dataset_name")
    data = datasets.Dataset.from_list([DOC])
    config["custom_dataset"] = lambda **_: {
        "train": data,
        "valid": data,
        "test": data,
    }
    return ConfigurableTask(config=config)


@pytest.mark.parametrize(
    "response, expected",
    [(" hallway", 1), ("hallway", 1), ("hallway ", 1), ("office", 0), ("", 0)],
)
def test_white_space_around_the_answer_is_ignored(babi_task, response, expected):
    """Base models put a space before the answer, chat models and APIs do not."""
    doc = next(iter(babi_task.test_docs()))
    prompt = babi_task.fewshot_context(doc, num_fewshot=0)
    request = babi_task.construct_requests(doc, prompt, metadata=("babi", 0, 1))
    request.resps = [response]
    for ensemble in babi_task._filters:
        ensemble.apply([request])

    (filtered,) = request.filtered_resps.values()
    assert babi_task.process_results(doc, [filtered])["exact_match"] == expected
