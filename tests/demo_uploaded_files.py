"""Manual demo: list transcript filenames indexed in the vector store."""

import requests


BASE_URL = "http://127.0.0.1:8000"


def demo_uploaded_files() -> None:
    response = requests.get(f"{BASE_URL}/chat/files")
    response.raise_for_status()
    data = response.json()
    print(f"Collection   : {data['collection']}")
    print(f"Unique files : {data['unique_files']}\n")
    for filename in data["filenames"]:
        print(f"  - {filename}")


if __name__ == "__main__":
    demo_uploaded_files()
