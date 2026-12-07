"""Talk to the investigator assistant.

  python ask.py "Summarise case T00012345"
  python ask.py "show the top 5 cases in the queue"
  python ask.py --sample "Is case T00012345 sanctioned?"
  python ask.py --backend anthropic "Summarise case T00012345"     (needs ANTHROPIC_API_KEY)
  python ask.py                                                    (type questions one by one)
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--backend", choices=["rules", "anthropic", "ollama"])
    args = parser.parse_args()

    python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        python = Path(sys.executable)
    os.environ["SAMPLE"] = "1" if args.sample else "0"
    if Path(sys.prefix) == Path(sys.base_prefix) and python != Path(sys.executable):
        sys.exit(subprocess.run([str(python), __file__] + sys.argv[1:], env=os.environ).returncode)

    sys.path.insert(0, str(ROOT))
    from src.assistant import Assistant, make_writer
    from src.common import config

    cfg = config()
    assistant = Assistant(cfg, writer=make_writer(cfg, args.backend))
    if args.question:
        print(assistant.ask(args.question))
        return
    print("Type a question, or press Enter on an empty line to stop.")
    while True:
        question = input("> ").strip()
        if not question:
            break
        print(assistant.ask(question), "\n")


if __name__ == "__main__":
    main()
