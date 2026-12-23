"""Command line: ``lob-gym <command>`` or ``python -m lob_gym <command>``."""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lob-gym", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download a dataset")
    fetch.add_argument("dataset", choices=["fi2010", "pulse"])
    fetch.add_argument("--symbol", default="700.HK", help="pulse only")
    fetch.add_argument("--date", default="2025-09-01", help="pulse only")

    train = commands.add_parser("train", help="train every scenario and seed of a config")
    train.add_argument("config", help="a name in configs/, such as pulse or fi2010")
    train.add_argument("--workers", type=int, default=1)
    train.add_argument("--only", help="one scenario of the config, or switch")

    report = commands.add_parser("report", help="score all policies, write tables and figures")
    report.add_argument("configs", nargs="*", default=["pulse", "fi2010"])

    commands.add_parser("v1", help="re-score the first version of the project")
    watch = commands.add_parser("watch", help="print the book while the imbalance rule trades it")
    watch.add_argument("--steps", type=int, default=5)

    args = parser.parse_args(argv)
    if args.command == "fetch":
        from lob_gym import datasets

        if args.dataset == "fi2010":
            path = datasets.fetch_fi2010()
        else:
            path = datasets.fetch_pulse(args.symbol, args.date)
        print(f"saved {path}")
    elif args.command == "train":
        from lob_gym.train import train_all

        train_all(args.config, args.workers, args.only)
    elif args.command == "report":
        from lob_gym.report import write_report

        write_report(args.configs)
    elif args.command == "v1":
        from lob_gym.v1 import rescore

        print(rescore().to_string(float_format="{:,.1f}".format))
    elif args.command == "watch":
        _watch(args.steps)


def _watch(steps: int) -> None:
    from lob_gym import HKEX_2025, EnvConfig, LOBEnv
    from lob_gym.datasets import load_pulse
    from lob_gym.policies import ImbalanceRule

    data, rule = load_pulse(), ImbalanceRule()
    env = LOBEnv(data.book, EnvConfig(fees=HKEX_2025), data.splits["test"])
    obs, _ = env.reset(options={"start": env.episode_starts()[0]})
    print(env.render())
    for _ in range(steps):
        obs, reward, *_ = env.step(rule(obs))
        print(f"\nreward {reward:+.2f} bps\n{env.render()}")


if __name__ == "__main__":
    main()
