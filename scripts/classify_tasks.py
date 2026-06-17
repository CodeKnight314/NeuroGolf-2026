"""Classify NeuroGolf 2026 tasks into categorical buckets and emit a CSV."""

import csv
import json
import pathlib
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "neurogolf-2026"
OUT = ROOT / "task_classification.csv"


def grid_dims(g):
    return (len(g), len(g[0]) if g else 0)


def color_set(g):
    s = set()
    for row in g:
        s.update(row)
    return s


def size_bucket(h, w):
    n = max(h, w)
    if n <= 3:
        return "tiny(<=3)"
    if n <= 6:
        return "small(4-6)"
    if n <= 10:
        return "medium(7-10)"
    if n <= 20:
        return "large(11-20)"
    return "xlarge(21-30)"


def size_relation(in_dim, out_dim):
    ih, iw = in_dim
    oh, ow = out_dim
    if ih == oh and iw == ow:
        return "same_size"
    if oh > ih or ow > iw:
        # check exact integer multiple
        if ih > 0 and iw > 0 and oh % ih == 0 and ow % iw == 0 and oh // ih == ow // iw:
            k = oh // ih
            return f"output_scaled_{k}x"
        if oh >= ih and ow >= iw:
            return "output_larger"
        return "output_mixed"
    if oh < ih or ow < iw:
        return "output_smaller"
    return "other"


def is_symmetric_h(g):
    return all(row == row[::-1] for row in g)


def is_symmetric_v(g):
    return g == g[::-1]


def classify_task(task):
    train = task.get("train", [])
    test = task.get("test", [])
    arcgen = task.get("arc-gen", [])
    all_examples = train + test + arcgen

    if not all_examples:
        return None

    # input/output dimensions
    in_dims = [grid_dims(ex["input"]) for ex in all_examples]
    out_dims = [grid_dims(ex["output"]) for ex in all_examples]

    # check constancy
    in_size_constant = len(set(in_dims)) == 1
    out_size_constant = len(set(out_dims)) == 1

    # representative dims
    ih, iw = in_dims[0]
    oh, ow = out_dims[0]

    # size relation - use first example, but report whether consistent
    relations = [size_relation(i, o) for i, o in zip(in_dims, out_dims)]
    relation_consistent = len(set(relations)) == 1
    primary_relation = Counter(relations).most_common(1)[0][0]

    # color analyses
    in_colors_per = [color_set(ex["input"]) for ex in all_examples]
    out_colors_per = [color_set(ex["output"]) for ex in all_examples]
    in_colors_union = set().union(*in_colors_per) if in_colors_per else set()
    out_colors_union = set().union(*out_colors_per) if out_colors_per else set()

    # per-example color counts
    in_color_count_typical = Counter(len(c) for c in in_colors_per).most_common(1)[0][0]
    out_color_count_typical = Counter(len(c) for c in out_colors_per).most_common(1)[0][0]

    # color palette behavior per example
    palette_behaviors = []
    for ci, co in zip(in_colors_per, out_colors_per):
        if ci == co:
            palette_behaviors.append("same_palette")
        elif co.issubset(ci):
            palette_behaviors.append("colors_removed")
        elif ci.issubset(co):
            palette_behaviors.append("colors_added")
        else:
            palette_behaviors.append("colors_changed")
    palette_behavior = Counter(palette_behaviors).most_common(1)[0][0]

    # symmetry of outputs
    out_h_sym = sum(is_symmetric_h(ex["output"]) for ex in all_examples)
    out_v_sym = sum(is_symmetric_v(ex["output"]) for ex in all_examples)
    n_total = len(all_examples)
    output_h_symmetric = out_h_sym == n_total
    output_v_symmetric = out_v_sym == n_total

    # whether output is identical to input
    identity_matches = sum(1 for ex in all_examples if ex["input"] == ex["output"])

    # whether output uses only background (single color)
    out_solid = sum(1 for c in out_colors_per if len(c) == 1)

    # number of cells changed if same shape
    if in_size_constant and out_size_constant and (ih, iw) == (oh, ow):
        diff_counts = []
        for ex in all_examples:
            d = 0
            for r in range(ih):
                for c in range(iw):
                    if ex["input"][r][c] != ex["output"][r][c]:
                        d += 1
            diff_counts.append(d)
        avg_diff = sum(diff_counts) / len(diff_counts)
        total_cells = ih * iw
        change_fraction = avg_diff / total_cells if total_cells else 0
        if change_fraction == 0:
            change_bucket = "no_change"
        elif change_fraction < 0.1:
            change_bucket = "sparse_change(<10%)"
        elif change_fraction < 0.5:
            change_bucket = "moderate_change(10-50%)"
        elif change_fraction < 0.9:
            change_bucket = "heavy_change(50-90%)"
        else:
            change_bucket = "near_total_change(>=90%)"
    else:
        change_bucket = "n/a"

    # higher-level transformation guess
    # priority: scaling/tiling > shrinking > recolor > spatial-only
    if "output_scaled" in primary_relation:
        transform = "scale_or_tile"
    elif primary_relation == "output_smaller":
        transform = "downsample_or_crop"
    elif primary_relation == "output_larger":
        transform = "expand"
    elif primary_relation == "output_mixed":
        transform = "reshape_mixed"
    else:
        # same size
        if change_bucket == "no_change":
            transform = "identity"
        elif palette_behavior == "same_palette" and change_bucket in ("sparse_change(<10%)", "moderate_change(10-50%)"):
            transform = "rearrange_or_fill"
        elif palette_behavior == "colors_added":
            transform = "fill_with_new_color"
        elif palette_behavior == "colors_removed":
            transform = "clear_colors"
        elif palette_behavior == "colors_changed":
            transform = "recolor"
        else:
            transform = "in_place_transform"

    return {
        "n_train": len(train),
        "n_test": len(test),
        "n_arc_gen": len(arcgen),
        "input_h": ih,
        "input_w": iw,
        "output_h": oh,
        "output_w": ow,
        "input_size_bucket": size_bucket(ih, iw),
        "output_size_bucket": size_bucket(oh, ow),
        "input_size_constant": in_size_constant,
        "output_size_constant": out_size_constant,
        "size_relation": primary_relation,
        "size_relation_consistent": relation_consistent,
        "input_color_count_typical": in_color_count_typical,
        "output_color_count_typical": out_color_count_typical,
        "input_palette_union_size": len(in_colors_union),
        "output_palette_union_size": len(out_colors_union),
        "palette_behavior": palette_behavior,
        "output_h_symmetric_all": output_h_symmetric,
        "output_v_symmetric_all": output_v_symmetric,
        "identity_examples": identity_matches,
        "solid_output_examples": out_solid,
        "same_shape_change_bucket": change_bucket,
        "transform_guess": transform,
    }


def main():
    rows = []
    files = sorted(TASK_DIR.glob("task*.json"))
    print(f"Found {len(files)} task files")
    for i, f in enumerate(files, 1):
        try:
            with open(f) as fp:
                task = json.load(fp)
            row = classify_task(task)
            if row is None:
                continue
            row["task_id"] = f.stem
            rows.append(row)
        except Exception as e:
            print(f"Error on {f.name}: {e}")
        if i % 50 == 0:
            print(f"  processed {i}/{len(files)}")

    fields = [
        "task_id",
        "n_train",
        "n_test",
        "n_arc_gen",
        "input_h",
        "input_w",
        "output_h",
        "output_w",
        "input_size_bucket",
        "output_size_bucket",
        "input_size_constant",
        "output_size_constant",
        "size_relation",
        "size_relation_consistent",
        "input_color_count_typical",
        "output_color_count_typical",
        "input_palette_union_size",
        "output_palette_union_size",
        "palette_behavior",
        "output_h_symmetric_all",
        "output_v_symmetric_all",
        "identity_examples",
        "solid_output_examples",
        "same_shape_change_bucket",
        "transform_guess",
    ]

    with open(OUT, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    print(f"Wrote {len(rows)} rows to {OUT}")

    # quick summary
    print("\nDistribution of transform_guess:")
    for k, v in Counter(r["transform_guess"] for r in rows).most_common():
        print(f"  {k}: {v}")
    print("\nDistribution of size_relation:")
    for k, v in Counter(r["size_relation"] for r in rows).most_common():
        print(f"  {k}: {v}")
    print("\nDistribution of palette_behavior:")
    for k, v in Counter(r["palette_behavior"] for r in rows).most_common():
        print(f"  {k}: {v}")
    print("\nDistribution of input_size_bucket:")
    for k, v in Counter(r["input_size_bucket"] for r in rows).most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
