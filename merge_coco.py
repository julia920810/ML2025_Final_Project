import json
import argparse
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple

"""
python merge_coco.py --inputs instances_default_1.json instances_default_2.json instances_default_3.json instances_default_4.json instances_default_5.json instances_default_6.json --output merge.json
"""
def natural_key(s: str) -> Tuple:
    """
    Natural sort key: 'img_2.jpg' < 'img_10.jpg'
    """
    parts = re.split(r'(\d+)', s)
    key = []
    for p in parts:
        if p.isdigit():
            key.append(int(p))
        else:
            key.append(p.lower())
    return tuple(key)

def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def ensure_categories_consistent(all_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Require that categories are identical by (id, name) mapping.
    Return the categories to use.
    """
    base = all_data[0].get("categories", [])
    base_map = {(c["id"], c.get("name", "")) for c in base}

    for i, d in enumerate(all_data[1:], start=2):
        cats = d.get("categories", [])
        cat_map = {(c["id"], c.get("name", "")) for c in cats}
        if cat_map != base_map:
            raise ValueError(
                f"Categories mismatch between file#1 and file#{i}.\n"
                f"Please ensure all tasks used the same categories (id/name)."
            )
    return base

def merge_coco(json_paths: List[Path]) -> Dict[str, Any]:
    all_data = [load_json(p) for p in json_paths]

    categories = ensure_categories_consistent(all_data)

    # Collect all images + annotations, but dedupe images by file_name
    images_by_name: Dict[str, Dict[str, Any]] = {}
    anns_pool: List[Tuple[str, Dict[str, Any]]] = []  # (file_name, ann)

    # For each file, build old image_id -> file_name map
    for data in all_data:
        oldid_to_name = {}
        for img in data.get("images", []):
            fn = img["file_name"]
            oldid_to_name[img["id"]] = fn

            # Keep the first occurrence of an image with same file_name
            if fn not in images_by_name:
                images_by_name[fn] = img.copy()

        for ann in data.get("annotations", []):
            old_img_id = ann["image_id"]
            if old_img_id not in oldid_to_name:
                # annotation references missing image in that json
                continue
            fn = oldid_to_name[old_img_id]
            anns_pool.append((fn, ann.copy()))

    # Sort images by file_name (natural sort)
    sorted_fns = sorted(images_by_name.keys(), key=natural_key)

    # Reassign image ids
    new_images: List[Dict[str, Any]] = []
    fn_to_newid: Dict[str, int] = {}
    for new_id, fn in enumerate(sorted_fns, start=1):
        img = images_by_name[fn].copy()
        img["id"] = new_id
        new_images.append(img)
        fn_to_newid[fn] = new_id

    # Reassign annotation ids + image_id
    new_anns: List[Dict[str, Any]] = []
    ann_id = 1
    for fn, ann in anns_pool:
        if fn not in fn_to_newid:
            continue
        ann["id"] = ann_id
        ann["image_id"] = fn_to_newid[fn]
        new_anns.append(ann)
        ann_id += 1

    # Optional: merge "info"/"licenses" (take from first file if exists)
    out: Dict[str, Any] = {}
    if "info" in all_data[0]:
        out["info"] = all_data[0]["info"]
    if "licenses" in all_data[0]:
        out["licenses"] = all_data[0]["licenses"]

    out["images"] = new_images
    out["annotations"] = new_anns
    out["categories"] = categories

    return out

def main():
    ap = argparse.ArgumentParser(description="Merge multiple COCO JSON files and reindex by file_name.")
    ap.add_argument("--inputs", nargs="+", required=True, help="Input COCO json files, e.g. task1.json task2.json")
    ap.add_argument("--output", required=True, help="Output merged json path")
    args = ap.parse_args()
    print(">>> merge.py is running")

    json_paths = [Path(p) for p in args.inputs]
    for p in json_paths:
        if not p.exists():
            raise FileNotFoundError(f"Not found: {p}")

    merged = merge_coco(json_paths)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"✅ Done. Merged {len(json_paths)} files")
    print(f"   images: {len(merged['images'])}")
    print(f"   annotations: {len(merged['annotations'])}")
    print(f"   output: {out_path}")

if __name__ == "__main__":
    main()
