"""``python -m miles.backends.sglang_utils.keyed_router --api-key-file PATH <sglang_router.launch_router argv>``

The SGLang router with the engines' API key (miles.utils.engine_auth) read from a file in-process:
``--api-key`` on the router's own command line would show the key in ``ps`` and in the job logs.
The router sends the key to the workers (health checks, worker info) and checks it on requests.
"""

import sys

from miles.utils.engine_auth import read_api_key_file


def split_key_file_argv(argv: list[str]) -> tuple[str, list[str]]:
    """(key file, the router's own argv) from ``--api-key-file PATH`` anywhere in ``argv``."""
    if "--api-key-file" not in argv:
        raise SystemExit("keyed_router: --api-key-file PATH is required")
    i = argv.index("--api-key-file")
    if i + 1 >= len(argv):
        raise SystemExit("keyed_router: --api-key-file needs a path")
    if "--api-key" in argv:
        raise SystemExit("keyed_router: pass the key by file only, not --api-key")
    return argv[i + 1], argv[:i] + argv[i + 2 :]


def router_launch_argv(interpreter_prefix: list[str], router_argv: list[str], key_file: str | None) -> list[str]:
    """The router's launch command: through this module with the key file when engines are keyed, else
    sglang_router.launch_router as before. Only the file's path is on the command line."""
    if key_file:
        return [*interpreter_prefix, "-m", "miles.backends.sglang_utils.keyed_router", "--api-key-file", key_file,
                *router_argv]
    return [*interpreter_prefix, "-m", "sglang_router.launch_router", *router_argv]


def main(argv: list[str] | None = None) -> None:
    from sglang_router.launch_router import launch_router, parse_router_args

    path, router_argv = split_key_file_argv(sys.argv[1:] if argv is None else argv)
    router_args = parse_router_args(router_argv)
    router_args.api_key = read_api_key_file(path)
    launch_router(router_args)


if __name__ == "__main__":
    main()
