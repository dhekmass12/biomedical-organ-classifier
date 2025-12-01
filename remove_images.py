"""Utility script to trim each class folder in dataset/ to a fixed size."""

from pathlib import Path


DATASET_DIR = Path("dataset")
KEEP_PER_CLASS = 2000
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def collect_images(folder: Path):
	files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS]
	files.sort()
	return files


def trim_folder(folder: Path):
	images = collect_images(folder)
	if len(images) <= KEEP_PER_CLASS:
		return 0
	to_remove = images[KEEP_PER_CLASS:]
	for img in to_remove:
		try:
			img.unlink()
		except OSError as exc:
			print(f"Failed removing {img}: {exc}")
	return len(to_remove)


def main():
	if not DATASET_DIR.exists():
		raise SystemExit(f"Dataset directory {DATASET_DIR} does not exist")

	total_removed = 0
	for sub in sorted(DATASET_DIR.iterdir()):
		if not sub.is_dir():
			continue
		removed = trim_folder(sub)
		total_removed += removed
		print(f"{sub.name}: removed {removed} files")

	print(f"Done. Total removed: {total_removed}")


if __name__ == "__main__":
	main()