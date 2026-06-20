"""
CLI for the Multi-source Research Agent.

Usage:
  python main.py research "How does RAG compare to fine-tuning?"
  python main.py research "What are the latest advances in protein folding?"
  python main.py ingest docs/my_notes.txt
  python main.py status
"""

import sys
from agent import ResearchAgent
from rich.console import Console

console = Console()


def usage():
    console.print("""
[bold]Multi-source Research Agent[/bold]

Commands:
  [cyan]research <question>[/cyan]   Research a topic across web + arXiv + local docs
  [cyan]ingest <file>[/cyan]         Add a .txt or .pdf to the local knowledge base
  [cyan]status[/cyan]                Show local doc count

Examples:
  python main.py research "How does retrieval augmented generation work?"
  python main.py research "What are the latest transformer architectures for NLP?"
  python main.py ingest docs/my_notes.txt
""")


def main():
    if len(sys.argv) < 2:
        usage()
        return

    command = sys.argv[1].lower()
    agent   = ResearchAgent()

    if command == "research":
        if len(sys.argv) < 3:
            console.print("[red]Please provide a question.[/red]")
            return
        question = " ".join(sys.argv[2:])
        agent.research(question)

    elif command == "ingest":
        if len(sys.argv) < 3:
            console.print("[red]Please provide a file path.[/red]")
            return
        agent.ingest_file(sys.argv[2])

    elif command == "status":
        n = agent.collection.count()
        console.print(f"Local knowledge base: [cyan]{n}[/cyan] chunks")

    else:
        console.print(f"[red]Unknown command:[/red] {command}")
        usage()


if __name__ == "__main__":
    main()
