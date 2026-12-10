import argparse
import json
import sys
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

from .database import CorpusChanged, CorpusUnavailable, PgVectorStore, database_url, migrate
from .domain import load_corpus
from .embeddings import LocalEmbeddings
from .evaluation import evaluate
from .service import checked_embeddings, compose_answer, index_corpus, search


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(prog="python -m campus_vector")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="create the extension, tables and indexes")
    index = commands.add_parser("index", help="synchronize the database with a corpus")
    index.add_argument("--corpus", type=Path)
    for name in ("ask", "explain"):
        command = commands.add_parser(name)
        command.add_argument("question")
    evaluation = commands.add_parser(
        "evaluate", help="compare search modes on the labeled demo questions"
    )
    evaluation.add_argument("--details", action="store_true")
    args = parser.parse_args()
    url = database_url()
    resources = files("campus_vector").joinpath("resources")
    if args.command == "migrate":
        migrate(url)
        print("Schema ready.")
        return

    try:
        with PgVectorStore(url) as store:
            embedder = LocalEmbeddings()
            if args.command == "index":
                if args.corpus:
                    result = index_corpus(store, embedder, load_corpus(args.corpus))
                else:
                    from importlib.resources import as_file

                    with as_file(resources.joinpath("knowledge.json")) as path:
                        result = index_corpus(store, embedder, load_corpus(path))
                output = asdict(result)
            elif args.command == "ask":
                output = asdict(compose_answer(search(store, embedder, args.question, "hybrid", 3)))
            elif args.command == "explain":
                vector = checked_embeddings(embedder, [args.question])[0]
                for mode in ("semantic", "exact"):
                    print(f"\n{mode.upper()}\n{store.explain(vector, mode)}")
                return
            else:
                examples = json.loads(
                    resources.joinpath("questions.json").read_text(encoding="utf-8")
                )
                output = evaluate(store, embedder, examples)
                if not args.details:
                    output.pop("outcomes")
        print(json.dumps(output, ensure_ascii=False, indent=2))
    except (CorpusUnavailable, CorpusChanged, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
