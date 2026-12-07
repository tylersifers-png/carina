"""The ``carina`` command.

    carina [--data DIR] [--decisions DIR] COMMAND ...

Commands:
    refresh market|sec ...  refresh market data or SEC financial facts
    sec-source ...          preserve complete SEC issuer source responses
    sec-filings ...         preserve bounded original financial filings
    sec-taxonomy ...        plan and verify XBRL taxonomy dependencies
    sec-normalize ...       build and query offline filing-level financial facts
    share-classes capture|verify
                            capture cover-page share counts by share class from filings
    index-membership capture|verify
                            capture and verify official index announcements (evidence only)
    collect | build | verify  capture SEC facts and new companies, build, verify
    macro refresh|verify    refresh macro series and record their revisions
    index refresh|verify|import-company
                            refresh the benchmark bars, a dataset apart from the companies
    alpaca capture|verify   capture Alpaca daily bars and corporate actions as a reference dataset
    history capture|build|verify
                            stitch closed daily price histories from decided source segments
    crosscheck alpaca --out FILE
                            report where the Yahoo bars and the Alpaca reference differ
    audit financial|market  audit a verified dataset
    export SOURCE... --out DIR
                            write parquet files or datasets as CSV for scratch analysis

``--data`` (or ``CARINA_DATA``) is the directory holding ``staged/``, ``runs/``
and ``receipts/``. ``--decisions`` (or ``CARINA_DECISIONS``) holds the decision
files. Run ``carina COMMAND --help`` for a command's options.
"""

from __future__ import annotations

import sys

from carina import settings


def _store(action):
    def run(argv):
        from carina import store

        return store.main([action, *argv]) or 0

    return run


def _refresh(argv):
    if argv and argv[0] == "sec":
        from carina import sec_refresh

        return sec_refresh.main(argv[1:])
    from carina import refresh

    return refresh.main(argv)


def _macro(argv):
    from carina import macro

    return macro.main(argv)


def _index(argv):
    from carina import index

    return index.main(argv)


def _alpaca(argv):
    from carina import alpaca

    return alpaca.main(argv)


def _history(argv):
    from carina import history

    return history.main(argv)


def _share_classes(argv):
    from carina import share_classes

    return share_classes.main(argv)


def _crosscheck(argv):
    from carina import crosscheck

    return crosscheck.main(argv)


def _audit(argv):
    from carina import audit

    kinds = {"financial": audit.financial, "market": audit.market}
    if not argv or argv[0] not in kinds:
        raise SystemExit("usage: carina audit {financial,market} ...")
    return kinds[argv[0]](argv[1:])


def _export(argv):
    from carina import export

    return export.main(argv)


def _sec_source(argv):
    from carina import sec_source

    return sec_source.main(argv)


def _sec_filings(argv):
    from carina import sec_filings

    return sec_filings.main(argv)


def _sec_taxonomy(argv):
    from carina import sec_taxonomy

    return sec_taxonomy.main(argv)


def _sec_normalize(argv):
    from carina import financial_normalization

    return financial_normalization.main(argv)


def _index_membership(argv):
    from carina import index_membership

    return index_membership.main(argv)


COMMANDS = {
    "refresh": _refresh,
    "collect": _store("collect"),
    "build": _store("build"),
    "verify": _store("verify"),
    "macro": _macro,
    "index": _index,
    "alpaca": _alpaca,
    "history": _history,
    "crosscheck": _crosscheck,
    "audit": _audit,
    "export": _export,
    "sec-source": _sec_source,
    "sec-filings": _sec_filings,
    "sec-taxonomy": _sec_taxonomy,
    "sec-normalize": _sec_normalize,
    "share-classes": _share_classes,
    "index-membership": _index_membership,
}


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    options = {}
    while args and args[0] in {"--data", "--decisions"}:
        if len(args) < 2:
            raise SystemExit(f"{args[0]} needs a directory")
        options[args[0][2:]] = args[1]
        args = args[2:]
    if not args or args[0] in {"-h", "--help"} or args[0] not in COMMANDS:
        print(__doc__)
        return 0 if args and args[0] in {"-h", "--help"} else 2
    settings.configure(**options)
    return COMMANDS[args[0]](args[1:])
