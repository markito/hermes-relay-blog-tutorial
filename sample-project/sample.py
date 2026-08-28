"""Deterministic program used by the Hermes and NeMo Relay tutorial."""

VALUES = (7, 11, 13, 11)


def main() -> None:
    print(f"VALUE={sum(VALUES)}")


if __name__ == "__main__":
    main()

