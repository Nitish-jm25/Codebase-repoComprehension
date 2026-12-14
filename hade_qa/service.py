from hade_qa.pipeline import HadeQA
from hade_qa.schemas import IndexRequest, IndexStatus, QuestionRequest, AnswerResponse


class HadeQAService:
    """Thin integration adapter for FastAPI or task-worker callers."""

    def __init__(self, pipeline: HadeQA | None = None):
        self.pipeline = pipeline or HadeQA()

    def index_repository(self, request: IndexRequest) -> IndexStatus:
        return self.pipeline.index_repository(request.repository_path, request.project_id)

    def indexing_status(self, project_id: str) -> IndexStatus:
        return self.pipeline.get_status(project_id)

    def ask(self, request: QuestionRequest) -> AnswerResponse:
        return self.pipeline.ask(request)
