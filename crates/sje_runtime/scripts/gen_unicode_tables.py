#!/usr/bin/env python3
"""Generates `src/regexp_unicode_tables.rs` from the Unicode Character Database.

Usage: gen_unicode_tables.py <ucd-dir> <output.rs>

<ucd-dir> must contain these files of one Unicode version:
  PropertyAliases.txt, PropertyValueAliases.txt, PropList.txt,
  DerivedCoreProperties.txt, DerivedBinaryProperties.txt,
  DerivedNormalizationProps.txt, DerivedGeneralCategory.txt, Scripts.txt,
  ScriptExtensions.txt, CaseFolding.txt, emoji-data.txt, emoji-sequences.txt,
  emoji-zwj-sequences.txt
"""

import os
import re
import sys

MAX_CP = 0x10FFFF

# ECMAScript "Binary Unicode property aliases and their canonical property names".
BINARY_PROPERTIES = [
    "ASCII", "ASCII_Hex_Digit", "Alphabetic", "Any", "Assigned", "Bidi_Control",
    "Bidi_Mirrored", "Case_Ignorable", "Cased", "Changes_When_Casefolded",
    "Changes_When_Casemapped", "Changes_When_Lowercased", "Changes_When_NFKC_Casefolded",
    "Changes_When_Titlecased", "Changes_When_Uppercased", "Dash",
    "Default_Ignorable_Code_Point", "Deprecated", "Diacritic", "Emoji", "Emoji_Component",
    "Emoji_Modifier", "Emoji_Modifier_Base", "Emoji_Presentation", "Extended_Pictographic",
    "Extender", "Grapheme_Base", "Grapheme_Extend", "Hex_Digit", "IDS_Binary_Operator",
    "IDS_Trinary_Operator", "ID_Continue", "ID_Start", "Ideographic", "Join_Control",
    "Logical_Order_Exception", "Lowercase", "Math", "Noncharacter_Code_Point",
    "Pattern_Syntax", "Pattern_White_Space", "Quotation_Mark", "Radical",
    "Regional_Indicator", "Sentence_Terminal", "Soft_Dotted", "Terminal_Punctuation",
    "Unified_Ideograph", "Uppercase", "Variation_Selector", "White_Space", "XID_Continue",
    "XID_Start",
]

# ECMAScript "Binary Unicode properties of strings".
STRING_PROPERTIES = [
    "Basic_Emoji", "Emoji_Keycap_Sequence", "RGI_Emoji_Modifier_Sequence",
    "RGI_Emoji_Flag_Sequence", "RGI_Emoji_Tag_Sequence", "RGI_Emoji_ZWJ_Sequence",
]


def data_lines(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                yield [field.strip() for field in line.split(";")]


def parse_range(text):
    if ".." in text:
        lo, hi = text.split("..")
        return int(lo, 16), int(hi, 16)
    cp = int(text, 16)
    return cp, cp


def merge(ranges):
    out = []
    for lo, hi in sorted(ranges):
        if out and lo <= out[-1][1] + 1:
            if hi > out[-1][1]:
                out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


def complement(ranges):
    out = []
    next_cp = 0
    for lo, hi in ranges:
        if lo > next_cp:
            out.append((next_cp, lo - 1))
        next_cp = hi + 1
    if next_cp <= MAX_CP:
        out.append((next_cp, MAX_CP))
    return out


def read_props(ucd, files):
    props = {}
    for name in files:
        for fields in data_lines(os.path.join(ucd, name)):
            if len(fields) < 2:
                continue
            props.setdefault(fields[1], []).append(parse_range(fields[0]))
    return props


def main():
    ucd, out_path = sys.argv[1], sys.argv[2]
    with open(os.path.join(ucd, "Scripts.txt"), encoding="utf-8") as f:
        version = re.search(r"Scripts-(\d+\.\d+\.\d+)\.txt", f.readline()).group(1)

    # Property and value aliases.
    prop_aliases = {}
    for fields in data_lines(os.path.join(ucd, "PropertyAliases.txt")):
        prop_aliases[fields[1]] = [a for a in [fields[0]] + fields[2:] if a != fields[1]]
    value_aliases = {"gc": [], "sc": []}
    for fields in data_lines(os.path.join(ucd, "PropertyValueAliases.txt")):
        if fields[0] in value_aliases:
            value_aliases[fields[0]].append(fields[1:])

    # Binary properties.
    raw = read_props(ucd, [
        "PropList.txt", "DerivedCoreProperties.txt", "DerivedBinaryProperties.txt",
        "DerivedNormalizationProps.txt", "emoji-data.txt",
    ])
    gc_raw = read_props(ucd, ["DerivedGeneralCategory.txt"])
    binary = {}
    for name in BINARY_PROPERTIES:
        if name == "Any":
            # Matches every code point; the RegExp parser handles it without a table.
            continue
        elif name == "ASCII":
            binary[name] = [(0, 0x7F)]
        elif name == "Assigned":
            binary[name] = complement(merge(gc_raw["Cn"]))
        else:
            binary[name] = merge(raw[name])

    # General_Category: leaf values get tables; groups are unions of leaves.
    gc_values = []  # (short, long, aliases, leaves)
    for fields in value_aliases["gc"]:
        short, long_name, extra = fields[0], fields[1], fields[2:]
        gc_values.append((short, long_name, extra))
    leaf_tables = {}
    for short, _, _ in gc_values:
        if short in gc_raw:
            leaf_tables[short] = merge(gc_raw[short])
    assigned = merge(r for v in leaf_tables.values() for r in v)
    leaf_tables["Cn"] = merge(leaf_tables.get("Cn", []) + complement(assigned))
    gc_groups = {}
    for short, _, _ in gc_values:
        if short not in leaf_tables:
            gc_groups[short] = sorted(k for k in leaf_tables if k[0] == short[0]
                                      and (short != "LC" or k in ("Ll", "Lt", "Lu")))

    # Script and Script_Extensions.
    sc_values = [(f[0], f[1], f[2:]) for f in value_aliases["sc"]]
    long_of = {short: long_name for short, long_name, _ in sc_values}
    sc_raw = read_props(ucd, ["Scripts.txt"])
    script = {long_name: merge(sc_raw.get(long_name, [])) for _, long_name, _ in sc_values}
    listed = merge(r for v in script.values() for r in v)
    script["Unknown"] = merge(script["Unknown"] + complement(listed))
    scx_raw = read_props(ucd, ["ScriptExtensions.txt"])
    explicit = merge(r for v in scx_raw.values() for r in v)
    scx = {name: [] for name in script}
    for name, ranges in script.items():
        # Code points without an explicit Script_Extensions value use their Script value.
        cur = ranges
        for lo, hi in explicit:
            cur = [piece for r in cur for piece in subtract_range(r, lo, hi)]
        scx[name].extend(cur)
    for shorts, ranges in scx_raw.items():
        for short in shorts.split():
            scx[long_of[short]].extend(ranges)
    scx = {k: merge(v) for k, v in scx.items()}

    # Properties of strings.
    strings = {name: ([], []) for name in STRING_PROPERTIES}
    for fname in ["emoji-sequences.txt", "emoji-zwj-sequences.txt"]:
        for fields in data_lines(os.path.join(ucd, fname)):
            cps, kind = fields[0], fields[1]
            if kind not in strings:
                continue
            if ".." in cps or " " not in cps:
                strings[kind][0].append(parse_range(cps))
            else:
                strings[kind][1].append("".join(chr(int(c, 16)) for c in cps.split()))

    # Simple case folding: the `C` and `S` entries of CaseFolding.txt.
    folding = {}
    for fields in data_lines(os.path.join(ucd, "CaseFolding.txt")):
        if fields[1] in ("C", "S"):
            folding[int(fields[0], 16)] = int(fields[2], 16)

    write(out_path, version, prop_aliases, binary, gc_values, leaf_tables, gc_groups,
          sc_values, script, scx, strings, folding)


def subtract_range(r, lo, hi):
    a, b = r
    if hi < a or lo > b:
        return [r]
    out = []
    if a < lo:
        out.append((a, lo - 1))
    if b > hi:
        out.append((hi + 1, b))
    return out


def const_name(prefix, name):
    return prefix + re.sub(r"[^A-Za-z0-9]", "_", name).upper()


def rust_str(s):
    out = []
    for ch in s:
        cp = ord(ch)
        if 0x20 <= cp < 0x7F and ch not in '"\\':
            out.append(ch)
        else:
            out.append("\\u{%X}" % cp)
    return '"' + "".join(out) + '"'


def write(out_path, version, prop_aliases, binary, gc_values, leaf_tables, gc_groups,
          sc_values, script, scx, strings, folding):
    lines = [
        "// Generated by `crates/sje_runtime/scripts/gen_unicode_tables.py` from the",
        f"// Unicode {version} Character Database. Do not edit by hand.",
        "",
        "//! Unicode property tables for RegExp property escapes (`\\p{...}`).",
        "",
        "/// Sorted, non-overlapping code point ranges. Each entry packs one range as",
        "/// `start | (len - 1) << 21`.",
        "pub(crate) type Ranges = &'static [u32];",
        "",
        f"/// Unicode version of these tables.",
        f"#[allow(dead_code)]",
        f"pub(crate) const UNICODE_VERSION: &str = \"{version}\";",
        "",
    ]
    tables = []

    seen = {}

    def table(const, ranges):
        # Each entry packs a range as `start | (len - 1) << 21`, so a range spans at most
        # 2048 code points; longer ranges are split.
        packed = []
        for lo, hi in ranges:
            while lo <= hi:
                end = min(hi, lo + 2047)
                packed.append(lo | (end - lo) << 21)
                lo = end + 1
        key = tuple(packed)
        if key in seen:
            return seen[key]
        seen[key] = const
        items = ["0x%X," % e for e in packed]
        body = []
        line = "   "
        for item in items:
            if len(line) + len(item) + 1 > 100:
                body.append(line)
                line = "   "
            line += " " + item
        body.append(line)
        tables.append(f"static {const}: Ranges = &[\n" + "\n".join(body) + "\n];")
        return const

    def name_index(doc, const, entries):
        entries = sorted(entries)
        lines.append(f"/// {doc}")
        lines.append(f"pub(crate) static {const}: &[(&str, Ranges)] = &[")
        for name, target in entries:
            lines.append(f"    ({rust_str(name)}, {target}),")
        lines.append("];")
        lines.append("")

    # Binary properties and their aliases.
    entries = []
    for name in BINARY_PROPERTIES:
        if name == "Any":
            continue
        const = table(const_name("BIN_", name), binary[name])
        for alias in [name] + prop_aliases.get(name, []):
            entries.append((alias, const))
    name_index("Binary properties by name or alias, sorted by name.", "BINARY", entries)

    # General_Category leaves, plus groups as lists of leaves.
    leaf_const = {k: table(const_name("GC_", k), v) for k, v in sorted(leaf_tables.items())}
    entries = []
    group_entries = []
    for short, long_name, extra in gc_values:
        for alias in [short, long_name] + extra:
            if short in leaf_const:
                entries.append((alias, leaf_const[short]))
            else:
                group_entries.append((alias, gc_groups[short]))
    name_index("General_Category leaf values by name or alias, sorted by name.",
               "GENERAL_CATEGORY", entries)
    lines.append("/// General_Category group values by name or alias, sorted by name.")
    lines.append("pub(crate) static GENERAL_CATEGORY_GROUPS: &[(&str, &[Ranges])] = &[")
    for alias, leaves in sorted(group_entries):
        members = ", ".join(leaf_const[leaf] for leaf in leaves)
        lines.append(f"    ({rust_str(alias)}, &[{members}]),")
    lines.append("];")
    lines.append("")

    # Script and Script_Extensions share their value names.
    sc_entries = []
    scx_entries = []
    for short, long_name, extra in sc_values:
        sc_const = table(const_name("SC_", long_name), script[long_name])
        scx_const = table(const_name("SCX_", long_name), scx[long_name])
        for alias in [short, long_name] + extra:
            sc_entries.append((alias, sc_const))
            scx_entries.append((alias, scx_const))
    name_index("Script values by name or alias, sorted by name.", "SCRIPT", sc_entries)
    name_index("Script_Extensions values by name or alias, sorted by name.",
               "SCRIPT_EXTENSIONS", scx_entries)

    # Properties of strings: single code points plus a `\n`-separated list of sequences.
    lines.append("/// Properties of strings: name, single code points, and sequences separated by `\\n`.")
    lines.append("pub(crate) static STRING_PROPERTIES: &[(&str, Ranges, &str)] = &[")
    for name in sorted(STRING_PROPERTIES):
        singles, seqs = strings[name]
        const = table(const_name("STR_", name), merge(singles))
        joined = rust_str("\n".join(sorted(seqs)))
        lines.append(f"    ({rust_str(name)}, {const}, {joined}),")
    lines.append("];")
    lines.append("")

    def pairs(doc, const, entries):
        lines.append(f"/// {doc}")
        lines.append(f"pub(crate) static {const}: &[(u32, u32)] = &[")
        line = "   "
        for a, b in entries:
            item = "(0x%X, 0x%X)," % (a, b)
            if len(line) + len(item) + 1 > 100:
                lines.append(line)
                line = "   "
            line += " " + item
        lines.append(line)
        lines.append("];")
        lines.append("")

    pairs("Simple case folding as `(code point, folded code point)`, sorted by code point.",
          "SIMPLE_CASE_FOLDING", sorted(folding.items()))
    pairs("Simple case folding as `(folded code point, code point)`, sorted.",
          "SIMPLE_CASE_FOLDING_SOURCES", sorted((b, a) for a, b in folding.items()))

    lines.extend(tables)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
