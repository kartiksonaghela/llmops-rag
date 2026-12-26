from deepeval.dataset.dataset import EvaluationDataset
from deepeval.test_case.llm_test_case import LLMTestCase
from pathlib import Path
from src.app.rag_workflow import graph
from src.config.parameter_config import params_config


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
golden_params = params_config["golden_dataset"]
evaluation_params = params_config["evaluation_dataset"]

GOLDENS_PATH = (
    ROOT_DIR / "data" / "evaluation" / "goldens" / f"{golden_params['filename']}.json"
)
EVALUATION_DATA_DIR = ROOT_DIR / "data" / "evaluation" / "eval_dataset"
EVALUATION_DATA_DIR.mkdir(exist_ok=True, parents=True)


def generate_evaluation_dataset() -> Path:
    """Run the golden questions through RAG and save the evaluation cases."""
    golden_dataset = EvaluationDataset()
    golden_dataset.add_goldens_from_json_file(file_path=GOLDENS_PATH)
    eval_dataset = EvaluationDataset()

    print(f"Running {len(golden_dataset.goldens)} golden questions through RAG.")
    for index, golden in enumerate(golden_dataset.goldens, start=1):
        print(f"Question {index}/{len(golden_dataset.goldens)}...")
        final_state = graph.invoke({"query": golden.input})
        test_case = LLMTestCase(
            input=golden.input,
            actual_output=final_state.get("response"),
            expected_output=golden.expected_output,
            retrieval_context=[
                doc.page_content for doc in final_state.get("retrieved_docs", [])
            ],
        )
        eval_dataset.add_test_case(test_case=test_case)

    output_file = evaluation_params["filename"]
    eval_dataset.save_as(
        file_type="json",
        directory=EVALUATION_DATA_DIR,
        file_name=output_file,
        include_test_cases=True,
    )
    output_path = EVALUATION_DATA_DIR / f"{output_file}.json"
    print(f"Saved evaluation dataset to {output_path}.")
    return output_path


if __name__ == "__main__":
    generate_evaluation_dataset()
