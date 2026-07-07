import argparse
import json
import os


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def norm_key(x):
    if x is None:
        return ""
    return str(x).strip()


def get_prediction(row, answer_field):
    for key in [answer_field, "final_answer", "prediction", "generated_answer", "answer", "final_answer_raw"]:
        if key in row and row[key] is not None:
            return row[key]
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--process_path", required=True)
    parser.add_argument("--summary_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--answer_field", default="final_answer")
    args = parser.parse_args()

    process_rows = read_jsonl(args.process_path)
    summary_rows = read_jsonl(args.summary_path)

    by_id = {}
    by_global_index = {}
    by_selected_index = {}

    for i, row in enumerate(summary_rows):
        pred = get_prediction(row, args.answer_field)
        packed = {
            "prediction": pred,
            "summary_row": row,
            "summary_order": i,
        }

        for k in ["id", "query_id"]:
            v = norm_key(row.get(k))
            if v:
                by_id[v] = packed

        for k in ["global_query_index", "source_row_index"]:
            if row.get(k) is not None:
                by_global_index[int(row[k])] = packed

        for k in ["selected_query_index", "local_query_index", "legal_query_index"]:
            if row.get(k) is not None:
                by_selected_index[int(row[k])] = packed

    out = []
    missing = []

    for i, p in enumerate(process_rows):
        match = None

        for k in ["id", "query_id"]:
            v = norm_key(p.get(k))
            if v and v in by_id:
                match = by_id[v]
                break

        if match is None:
            for k in ["global_query_index", "source_row_index"]:
                if p.get(k) is not None and int(p[k]) in by_global_index:
                    match = by_global_index[int(p[k])]
                    break

        # For legal q0_500, official legal-only order should align with selected_query_index.
        if match is None and i in by_selected_index:
            match = by_selected_index[i]

        # Final fallback: line order.
        if match is None and i < len(summary_rows):
            pred = get_prediction(summary_rows[i], args.answer_field)
            match = {"prediction": pred, "summary_row": summary_rows[i], "summary_order": i}

        if match is None:
            missing.append(i)
            pred = ""
        else:
            pred = match["prediction"]

        item = dict(p)
        item["generate_response"] = pred
        out.append(item)

    write_jsonl(args.output_path, out)

    print(f"Process rows: {len(process_rows)}")
    print(f"Summary rows: {len(summary_rows)}")
    print(f"Wrote official generate file: {args.output_path}")
    print(f"Missing predictions: {len(missing)}")
    if missing[:10]:
        print("First missing indices:", missing[:10])


if __name__ == "__main__":
    main()