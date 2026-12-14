import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from hade_qa.evaluation.dataset import load_dataset
from hade_qa.generation.generator import GeminiGenerator, MockGenerator
from hade_qa.evaluation.metrics import (
    dependency_chain_recall,
    file_level_recall,
    line_range_recall,
    ndcg,
    normalize_path,
    precision_at_k,
    reciprocal_rank,
    recall_at_k,
    unique_paths,
)
from hade_qa.pipeline import HadeQA
from hade_qa.schemas import QuestionRequest
from hade_qa.validation.citations import citation_precision, citation_recall
from hade_qa.validation.claim_validator import split_claims


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use Gemini; requires GEMINI_API_KEY and may incur API charges",
    )
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    if args.live and not os.getenv("GEMINI_API_KEY"):
        parser.error("--live requires GEMINI_API_KEY in this process environment")

    dataset_path = Path(args.dataset).resolve()
    cases = load_dataset(dataset_path)
    generator = GeminiGenerator() if args.live else MockGenerator()
    pipeline = HadeQA(generator=generator)
    reports = []
    for case in cases:
        repository = Path(case.repository)
        if not repository.is_absolute():
            repository = dataset_path.parent / repository
        index_status = pipeline.index_repository(str(repository.resolve()), case.project_id)
        query_started = perf_counter()
        response = pipeline.ask(QuestionRequest(
            project_id=case.project_id,
            question=case.question,
        ))
        query_seconds = perf_counter() - query_started
        retrieved = unique_paths([citation.file_path for citation in response.citations])
        relevant = set(case.expected_evidence_files)
        actual_ranges = [
            {
                "file_path": citation.file_path,
                "start_line": citation.start_line,
                "end_line": citation.end_line,
            }
            for citation in response.citations
        ]
        graph = pipeline.projects[case.project_id].graph
        graph_edges = [(edge.source, edge.target) for edge in graph]
        expected_evidence = [
            item
            for item in response.evidence
            if (
                any(
                    normalize_path(item.citation.file_path)
                    == normalize_path(expected.file_path)
                    and item.citation.start_line <= expected.end_line
                    and item.citation.end_line >= expected.start_line
                    for expected in case.expected_line_ranges
                )
                if case.expected_line_ranges
                else normalize_path(item.citation.file_path)
                in {normalize_path(path) for path in case.expected_evidence_files}
            )
        ]
        claims = split_claims(response.answer)
        claim_support_rate = (
            max(0, len(claims) - len(response.unsupported_claims)) / len(claims)
            if claims else None
        )
        unsupported_claim_rate = (
            len(response.unsupported_claims) / len(claims)
            if claims else None
        )
        chain_recall = dependency_chain_recall(
            case.expected_dependency_chains,
            retrieved,
            graph_edges,
        )
        reports.append({
            "question": case.question,
            "expected_evidence_files": sorted(relevant),
            "retrieved_files": retrieved,
            "missing_expected_files": sorted(
                path for path in relevant
                if normalize_path(path) not in {
                    normalize_path(item) for item in retrieved
                }
            ),
            "expected_line_ranges": [
                expected.model_dump() for expected in case.expected_line_ranges
            ],
            "indexing": index_status.model_dump(),
            "query_seconds": query_seconds,
            "abstained": response.abstained,
            "expected_abstention": case.expected_abstention,
            "answer": response.answer,
            "abstention_accuracy": (
                float(response.abstained == case.expected_abstention)
                if case.expected_abstention is not None else None
            ),
            "validation_status": response.validation_status,
            "unsupported_claims": response.unsupported_claims,
            "citation_errors": response.citation_errors,
            "citation_precision": citation_precision(response.answer, response.evidence),
            "citation_recall": citation_recall(response.answer, expected_evidence),
            "claim_support_rate": claim_support_rate,
            "unsupported_claim_rate": unsupported_claim_rate,
            f"precision_at_{args.k}": precision_at_k(relevant, retrieved, args.k),
            f"recall_at_{args.k}": recall_at_k(relevant, retrieved, args.k),
            "file_level_recall": file_level_recall(relevant, retrieved),
            "line_range_recall": line_range_recall(
                [item.model_dump() for item in case.expected_line_ranges],
                actual_ranges,
            ),
            "dependency_chain_recall": chain_recall,
            "mrr": reciprocal_rank(relevant, retrieved),
            f"ndcg_at_{args.k}": ndcg(relevant, retrieved, args.k),
            "answer_criteria": case.answer_criteria,
            "answer_criteria_evaluated": False,
        })

    metric_names = [
        f"precision_at_{args.k}",
        f"recall_at_{args.k}",
        "file_level_recall",
        "line_range_recall",
        "mrr",
        f"ndcg_at_{args.k}",
        "citation_precision",
        "citation_recall",
    ]
    summary = {
        metric: sum(row[metric] for row in reports) / max(len(reports), 1)
        for metric in metric_names
    }
    chain_values = [
        row["dependency_chain_recall"]
        for row in reports
        if row["dependency_chain_recall"] is not None
    ]
    summary["dependency_chain_recall"] = (
        sum(chain_values) / len(chain_values) if chain_values else None
    )
    for metric in ("abstention_accuracy", "claim_support_rate", "unsupported_claim_rate"):
        values = [row[metric] for row in reports if row[metric] is not None]
        summary[metric] = sum(values) / len(values) if values else None
    summary["mean_query_seconds"] = (
        sum(row["query_seconds"] for row in reports) / max(len(reports), 1)
    )
    print(json.dumps({
        "mode": "live" if args.live else "offline_mock",
        "dataset": str(dataset_path),
        "case_count": len(reports),
        "summary": summary,
        "cases": reports,
    }, indent=2))


if __name__ == "__main__":
    main()
