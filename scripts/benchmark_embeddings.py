import argparse
import json
from pathlib import Path
from time import perf_counter

from hade_qa.embeddings.embedding import EmbeddingProvider
from hade_qa.evaluation.dataset import load_dataset
from hade_qa.evaluation.embedding_benchmark import benchmark_provider


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare actual pretrained Jina embeddings with hashed fallback."
    )
    parser.add_argument("dataset", help="Evaluation dataset JSON")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    dataset_path = Path(args.dataset).resolve()
    cases = load_dataset(dataset_path)
    load_started = perf_counter()
    hashed = EmbeddingProvider(use_pretrained=False)
    hashed_load_seconds = perf_counter() - load_started
    report = {
        "method": "dense retrieval over the same parsed corpus and questions",
        "hashed_fallback": benchmark_provider(
            hashed, cases, dataset_path.parent, args.k
        ),
    }
    report["hashed_fallback"]["model_load_seconds"] = hashed_load_seconds
    try:
        load_started = perf_counter()
        pretrained = EmbeddingProvider(
            model_name="jinaai/jina-embeddings-v2-base-code",
            use_pretrained=True,
        )
        pretrained_load_seconds = perf_counter() - load_started
        report["pretrained"] = benchmark_provider(
            pretrained, cases, dataset_path.parent, args.k
        )
        report["pretrained"]["model_load_seconds"] = pretrained_load_seconds
    except RuntimeError as exc:
        report["pretrained_error"] = str(exc)
        print(json.dumps(report, indent=2))
        raise SystemExit(2) from exc
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
