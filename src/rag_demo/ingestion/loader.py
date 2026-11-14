from pathlib import Path

from pypdf import PdfReader
from docx import Document as DocxDocument

from rag_demo.models import Document


class DocumentLoader:
    """Load TXT, Markdown, PDF, and DOCX files from disk."""

    SUPPORTED = {".txt", ".md", ".markdown", ".pdf", ".docx"}

    def load_file(self, path: Path) -> Document:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix not in self.SUPPORTED:
            raise ValueError(f"Unsupported file type: {suffix or '[no extension]'}")
        if suffix == ".pdf":
            text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
        elif suffix == ".docx":
            doc = DocxDocument(str(path))
            text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            raise ValueError(f"No extractable text found in {path}")
        return Document(text=text, metadata={"source": str(path.resolve()), "filename": path.name})

    def load_directory(self, directory: Path) -> list[Document]:
        directory = Path(directory)
        if not directory.exists() or not directory.is_dir():
            raise FileNotFoundError(f"Document directory does not exist: {directory}")
        documents: list[Document] = []
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in self.SUPPORTED:
                try:
                    documents.append(self.load_file(path))
                except ValueError as exc:
                    print(f"Skipping {path}: {exc}")
        return documents
