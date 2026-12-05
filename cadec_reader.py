# I read CADEC v2, join each annotated mention with its SNOMED CT concepts, and save a mention table plus summary statistics
"""
Reads the CSIRO Adverse Drug Event Corpus (CADEC) v2 and builds one row per annotated mention:

  doc_id, drug, type (ADR / Drug / Disease / Symptom / Finding), spans, text,
  sct_codes, sct_names  (SNOMED CT concepts; some mentions have more than one, or none)

Outputs (both stay out of GitHub because data/ is git-ignored):
  data/cadec_mentions.csv      the mention table
Outputs that are safe to share (counts only, no review text):
  cadec_summary.json           counts by type, number of distinct SNOMED CT concepts, concept frequency profile

Run:  python cadec_reader.py
      python cadec_reader.py --cadec data/cadec/data/v2/cadec
"""
import argparse, collections, csv, json, os, re

PAIR = re.compile(r"(\d{5,20}|CONCEPT_LESS)\s*\|\s*([^|]*?)\s*\|")
SPANS_AT_END = re.compile(r"(\d+ \d+(?:;\d+ \d+)*)\s*$")


def norm_spans(s):
    """I turn '9 19;25 30' into a canonical key so the two annotation files can be matched."""
    return ";".join(sorted(p.strip() for p in s.split(";") if p.strip()))


def read_original(path):
    """I read the typed mentions (ADR, Drug, Disease, Symptom, Finding) from a brat .ann file."""
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3 or not parts[0].startswith("T"):
            continue
        typ, _, spans = parts[1].partition(" ")
        out[norm_spans(spans)] = {"type": typ, "text": parts[2]}
    return out


def read_sct(path):
    """I read the SNOMED CT links: one or more (code, name) pairs per mention, keyed by span."""
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2 or not parts[0].startswith("TT"):
            continue
        middle = parts[1]
        m = SPANS_AT_END.search(middle)
        if not m:
            continue
        pairs = PAIR.findall(middle[: m.start()] + " |")
        if not pairs and "CONCEPT_LESS" in middle:
            pairs = [("CONCEPT_LESS", "")]
        out[norm_spans(m.group(1))] = {"codes": [c for c, _ in pairs], "names": [n for _, n in pairs],
                                       "text": parts[2] if len(parts) > 2 else ""}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadec", default="data/cadec/data/v2/cadec")
    ap.add_argument("--out", default="data/cadec_mentions.csv")
    ap.add_argument("--summary", default="cadec_summary.json")
    args = ap.parse_args()

    text_dir = os.path.join(args.cadec, "text")
    docs = sorted(f[:-4] for f in os.listdir(text_dir) if f.endswith(".txt"))
    rows, unmatched_sct = [], 0
    for doc in docs:
        orig = read_original(os.path.join(args.cadec, "original", doc + ".ann"))
        sct = read_sct(os.path.join(args.cadec, "sct", doc + ".ann"))
        drug = doc.rsplit(".", 1)[0]
        for key, o in orig.items():
            s = sct.get(key, {"codes": [], "names": []})
            rows.append({"doc_id": doc, "drug": drug, "type": o["type"], "spans": key, "text": o["text"],
                         "sct_codes": ";".join(s["codes"]), "sct_names": ";".join(s["names"])})
        unmatched_sct += len(set(sct) - set(orig))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    types = collections.Counter(r["type"] for r in rows)
    linked = [r for r in rows if r["sct_codes"] and r["sct_codes"] != "CONCEPT_LESS"]
    concept_freq = collections.Counter(c for r in linked for c in r["sct_codes"].split(";") if c != "CONCEPT_LESS")
    adr_freq = collections.Counter(c for r in linked if r["type"] == "ADR"
                                   for c in r["sct_codes"].split(";") if c != "CONCEPT_LESS")
    summary = {
        "documents": len(docs),
        "mentions": len(rows),
        "mentions_by_type": dict(types.most_common()),
        "mentions_with_snomed_link": len(linked),
        "mentions_with_multiple_concepts": sum(";" in r["sct_codes"] for r in linked),
        "sct_lines_without_typed_match": unmatched_sct,
        "distinct_snomed_concepts": len(concept_freq),
        "distinct_snomed_concepts_in_ADRs": len(adr_freq),
        "concepts_seen_once": sum(1 for v in concept_freq.values() if v == 1),
        "concepts_seen_2_to_4_times": sum(1 for v in concept_freq.values() if 2 <= v <= 4),
        "concepts_seen_5_or_more": sum(1 for v in concept_freq.values() if v >= 5),
    }
    with open(args.summary, "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\nSaved {len(rows)} mentions to {args.out} (private) and counts to {args.summary}")


if __name__ == "__main__":
    main()
