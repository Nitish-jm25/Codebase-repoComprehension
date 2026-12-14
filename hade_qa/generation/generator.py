import os
import re
from abc import ABC, abstractmethod

from hade_qa.config import DEFAULT_GEMINI_MODEL


class AnswerGenerator(ABC):
    @abstractmethod
    def generate(self, question: str, evidence: str, intent: str, repair_instructions: str = "") -> str:
        raise NotImplementedError


class MockGenerator(AnswerGenerator):
    def generate(self, question: str, evidence: str, intent: str, repair_instructions: str = "") -> str:
        if not evidence.strip():
            return "I cannot answer this from the available repository evidence."
        first_block = evidence.split("\n\n", 1)[0]
        citation = re.search(r"\[[^\]\r\n]+:\d+(?:-\d+)?\]", first_block)
        if citation:
            source_lines = first_block.splitlines()[1:]
            source = " ".join(line.strip() for line in source_lines if line.strip())
            return f"{source} {citation.group(0)}".strip()
        return "I cannot answer this from the available repository evidence."


class GeminiGenerator(AnswerGenerator):
    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.model_name = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

    def generate(self, question: str, evidence: str, intent: str, repair_instructions: str = "") -> str:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=self.api_key)
            prompt = (
                "You are a repository code comprehension assistant. Answer only from the supplied evidence. "
                "Cite every factual sentence inline using an exact supplied location in the form "
                "[file_path:start_line-end_line]. Never invent file paths or line numbers. "
                "If the evidence does not support an answer, explicitly abstain. "
                "Distinguish facts from uncertain inferences. "
                f"Intent: {intent}. Question: {question}\n\nEvidence:\n{evidence}\n"
                f"{repair_instructions}"
            )
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1),
            )
            return response.text or "I cannot answer this from the available repository evidence."
        except ImportError as exc:
            raise RuntimeError("Install the 'google-genai' optional dependency") from exc
