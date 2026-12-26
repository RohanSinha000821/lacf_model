"""Owner-approved evaluation restart; preserve all original source-code guards.

Only the historical reuse verifier needs a str-to-Path boundary adapter. The
original verifier, checksums, source fits and scoring code remain unchanged.
"""
import argparse
import logging
import hashlib
from pathlib import Path

from scripts.experiments.lacf_paper_a7_robustness import engine, reuse


class PathInputs:
    def __getattr__(self, name):
        return getattr(engine, name)

    @staticmethod
    def checkpoint_digest(path):
        return engine.checkpoint_digest(Path(path))


def install():
    reuse.e = PathInputs()


def protect_recovery():
    path = Path(__file__).resolve()
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    original = engine.guards

    def guarded(provenance):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Recovery entrypoint changed')
        original(provenance)

    engine.guards = guarded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('evaluate', 'report', 'verify'))
    args = parser.parse_args()
    install()
    protect_recovery()
    engine.torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.stage == 'evaluate':
        from scripts.experiments.lacf_paper_a7_robustness import evaluate
        evaluate.run()
    elif args.stage == 'report':
        from scripts.experiments.lacf_paper_a7_robustness import report
        report.main()
    else:
        reuse.verify()
        print('All historical reuse checks passed; no inference performed', flush=True)


if __name__ == '__main__':
    main()
