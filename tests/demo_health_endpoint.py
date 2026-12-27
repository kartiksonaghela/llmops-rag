"""Manual demo: call GET /health/dependencies and print each dependency status."""

import requests


BASE_URL = "http://127.0.0.1:8000"


def demo_dependency_health() -> None:
    response = requests.get(f"{BASE_URL}/health/dependencies")
    response.raise_for_status()
    health = response.json()

    print(f"Retriever : {health['retriever_health'].upper()}")
    if health["retriever_error"]:
        print(f"            error: {health['retriever_error']}")

    print(f"Generator : {health['llm_health'].upper()}")
    if health["llm_error"]:
        print(f"            error: {health['llm_error']}")

    print(f"\nOverall   : {health['overall_health'].upper()}")


if __name__ == "__main__":
    demo_dependency_health()
