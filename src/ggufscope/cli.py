from __future__ import annotations

import argparse
import json
import sys

from . import GGUFError, __version__, read


def size(count: float) -> str:
    for unit in ("B", "KiB", "MiB"):
        if count < 1024:
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1024
    return f"{count:.2f} GiB"


def show(model, context: int, tensors: bool) -> None:
    meta = model.metadata
    print(f"{meta.get('general.name', model.source.rpartition('/')[2])}\n")
    facts = [("architecture", meta.get("general.architecture", "?")), ("weights", f"{model.weights:,}"),
             ("file", f"{size(model.size)}, {model.bits:.2f} bits per weight")]
    for label, key in (("layers", "block_count"), ("context", "context_length")):
        if (value := model.arch(key)) is not None:
            facts.append((label, f"{value:,}" if isinstance(value, int) else str(value)))
    facts += [(label, meta[key]) for label, key in (("license", "general.license"),) if key in meta]
    if (cache := model.cache(context)) is not None:
        facts.append(("memory", f"about {size(model.size + cache)} with {context:,} tokens of context"))
    for label, value in facts:
        print(f"  {label:<14}{value}")
    print()
    for name, (count, weights, data) in model.by_type().items():
        print(f"  {name:<9}{count:>5} tensors{weights:>16,} weights{size(data):>13}")
    if tensors:
        print()
        for t in model.tensors:
            print(f"  {t.name:<34}{t.type:<9}{' x '.join(map(str, t.shape)):<18}{size(t.size or 0):>11}")
    if model.fetched:
        print(f"\nRead {size(model.fetched)} of {size(model.size)} over the network")


def compare(a, b) -> None:
    print(f"{'':<16}{'first':>14}{'second':>14}")
    for label, x, y in (("size", size(a.size), size(b.size)), ("bits per weight", f"{a.bits:.2f}", f"{b.bits:.2f}"),
                        ("weights", f"{a.weights:,}", f"{b.weights:,}")):
        print(f"{label:<16}{x:>14}{y:>14}")
    keys = sorted(k for k in a.metadata.keys() | b.metadata.keys() if a.metadata.get(k) != b.metadata.get(k))
    if keys:
        print("\nDifferent metadata")
        for key in keys:
            print(f"  {key}: {str(a.metadata.get(key, '(none)'))[:50]!r} -> {str(b.metadata.get(key, '(none)'))[:50]!r}")
    first, second = ({t.name: t for t in m.tensors} for m in (a, b))
    changed = sum(first[n].type != second[n].type for n in first.keys() & second.keys())
    print(f"\n{changed} tensors have another type, {len(first.keys() ^ second.keys())} are only in one file")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ggufscope", description="Look inside GGUF files without loading them.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")
    for name, text in {"show": "size, types and memory needs", "check": "find damage", "meta": "print all metadata",
                       "compare": "show what differs between two files"}.items():
        command = commands.add_parser(name, help=text)
        command.add_argument("file", help="path or web address of a GGUF file")
        if name == "compare":
            command.add_argument("other")
        if name == "show":
            command.add_argument("--context", type=int, default=4096, help="tokens to plan memory for")
            command.add_argument("--tensors", action="store_true", help="list every tensor")
    args = parser.parse_args(argv)
    try:
        model = read(args.file)
        if args.command == "show":
            show(model, args.context, args.tensors)
        elif args.command == "meta":
            print(json.dumps(model.metadata, indent=2, ensure_ascii=False, default=str))
        elif args.command == "compare":
            compare(model, read(args.other))
        else:
            found = model.problems()
            print("\n".join(found) if found else f"No problems in {len(model.tensors)} tensors.")
            return int(bool(found))
        return 0
    except (GGUFError, OSError, OverflowError) as error:
        print(f"ggufscope: {error}", file=sys.stderr)
        return 2
