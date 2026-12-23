import hashlib
import json
import os
import shutil
import time
import warnings
from pathlib import Path

from . import config
from .judge import retry_hint


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _import_rag():
    warnings.filterwarnings("ignore")
    os.environ["groq_cloud_api_key"] = config.RAG_API_KEY
    import rag_system_pipeline_codes as rag
    return rag


class RagAdapter:
    def __init__(self, chroma_dir=None):
        self.rag = _import_rag()
        self._override_llm()
        self.chroma_dir = Path(chroma_dir) if chroma_dir else config.CHROMA_DIR
        self.vecdb = None
        with open(config.CHUNK_MANIFEST_PATH, encoding="utf-8") as handle:
            manifest = json.load(handle)
        self._text_to_chunk_id = {
            _sha1(entry["text"]): entry["id"] for entry in manifest.values()
        }

    def _override_llm(self) -> None:
        from langchain_groq import ChatGroq
        self.rag.llm = ChatGroq(
            model_name=config.RAG_MODEL,
            groq_api_key=config.RAG_API_KEY,
            temperature=config.RAG_TEMPERATURE,
        )

    def load_or_build_index(self, rebuild: bool = True) -> int:
        if rebuild:
            _reset_dir(self.chroma_dir)
        else:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.vecdb = self.rag.vectordatabasemanager(str(self.chroma_dir))
        if rebuild:
            for pdf_path in sorted(config.DOCUMENT_DIR.glob("*.pdf")):
                self.rag.pdf_processing_manager(str(pdf_path))
            self.vecdb = self.rag.get_saved_vector_database_manager()
        return len(self.vecdb.get().get("ids", []))

    def retrieve(self, question: str):
        retriever = self.vecdb.as_retriever(search_kwargs={"k": config.RAG_TOP_K})
        return retriever.invoke(question)

    def _generate(self, question: str) -> str:
        last_error = None
        for attempt in range(config.RAG_MAX_RETRIES):
            try:
                return self.rag.get_the_answer(self.vecdb, question)
            except Exception as exc:
                last_error = exc
                hint = retry_hint(exc)
                if hint is not None:
                    if hint > config.RAG_MAX_WAIT_SECONDS:
                        raise RuntimeError(
                            f"RAG rate limit resets in {hint:.0f}s (above the {config.RAG_MAX_WAIT_SECONDS:.0f}s wait cap). "
                            "Swap RAG_API_KEY in .env and re-run the same command without --fresh; finished traces are reused."
                        )
                    time.sleep(hint + 1.0)
                else:
                    time.sleep(min(2.0 ** attempt, 60.0))
        raise RuntimeError(f"RAG generation failed after {config.RAG_MAX_RETRIES} attempts: {last_error}")

    def answer_and_context(self, question: str) -> dict:
        docs = self.retrieve(question)
        retrieval_context = [doc.page_content for doc in docs]
        raw_answer = self._generate(question)
        marker = "\n\nSource Used For Generating The Answer\n"
        actual_output = (
            raw_answer.split(marker, 1)[0].strip() if marker in raw_answer else raw_answer.strip()
        )
        retrieved_ids = [self._text_to_chunk_id.get(_sha1(text)) for text in retrieval_context]
        return {
            "actual_output": actual_output,
            "retrieval_context": retrieval_context,
            "retrieved_ids": retrieved_ids,
        }
