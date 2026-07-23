from pathlib import Path

from datasets import load_dataset


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    output_path = project_root / "data" / "wikitext2_train.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    lines = [row["text"].strip() for row in dataset if row["text"].strip()]
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(lines)} non-empty lines to {output_path}")


if __name__ == "__main__":
    main()
