import typer
from rich import print

from rag_demo.services import build_pipeline

app = typer.Typer(help="Index documents and ask questions against your RAG knowledge base.")


@app.command()
def index(directory: str = "./data") -> None:
    """Load, chunk, embed, and store documents from DIRECTORY."""
    pipeline = build_pipeline()
    count = pipeline.index_directory(directory)
    print(f"[green]Indexed {count} chunks.[/green]")


@app.command()
def ask(question: str) -> None:
    """Ask a question using the indexed documents."""
    pipeline = build_pipeline()
    answer, sources = pipeline.answer(question)
    print(f"\n[bold]Answer[/bold]\n{answer}\n")
    print("[bold]Sources[/bold]")
    for item in sources:
        print(f"- {item.chunk.metadata.get('filename', 'unknown')} (distance={item.distance:.4f})")


if __name__ == "__main__":
    app()
