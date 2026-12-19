//! Parses the YAML frontmatter of a Test262 test file.
//!
//! The parser reads only the keys that the runner uses: `includes`, `flags`,
//! `features`, and `negative`. Test262 writes these keys at the start of a
//! line, with a flow sequence (`[a, b]`) or a block sequence (`- a` on the
//! next lines). `negative` is a mapping with the `phase` and `type` keys.

/// The phase in which a negative test expects an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Parse,
    Resolution,
    Runtime,
}

/// The error that a negative test expects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Negative {
    pub phase: Phase,
    /// The name of the error constructor, for example `SyntaxError`.
    pub error_type: String,
}

/// The frontmatter keys of a test that the runner uses.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Metadata {
    pub includes: Vec<String>,
    pub flags: Vec<String>,
    pub features: Vec<String>,
    pub negative: Option<Negative>,
}

impl Metadata {
    pub fn has_flag(&self, flag: &str) -> bool {
        self.flags.iter().any(|f| f == flag)
    }
}

/// Parses the frontmatter of `source`. Returns `None` when the source has no
/// frontmatter or the frontmatter has an invalid `negative` key.
pub fn parse(source: &str) -> Option<Metadata> {
    let start = source.find("/*---")? + "/*---".len();
    let end = start + source[start..].find("---*/")?;
    let yaml = &source[start..end];

    let mut meta = Metadata::default();
    let mut lines = yaml.lines().peekable();
    while let Some(line) = lines.next() {
        if line.starts_with([' ', '\t']) {
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        let target = match key.trim() {
            "includes" => &mut meta.includes,
            "flags" => &mut meta.flags,
            "features" => &mut meta.features,
            "negative" => {
                let mut phase = None;
                let mut error_type = None;
                while let Some(next) = lines.next_if(|l| l.starts_with([' ', '\t'])) {
                    let Some((k, v)) = next.split_once(':') else {
                        continue;
                    };
                    match k.trim() {
                        "phase" => phase = Some(v.trim()),
                        "type" => error_type = Some(v.trim().to_owned()),
                        _ => {}
                    }
                }
                let phase = match phase? {
                    "parse" => Phase::Parse,
                    "resolution" => Phase::Resolution,
                    "runtime" => Phase::Runtime,
                    _ => return None,
                };
                meta.negative = Some(Negative {
                    phase,
                    error_type: error_type?,
                });
                continue;
            }
            _ => continue,
        };
        if let Some(list) = value.strip_prefix('[') {
            let list = list.split(']').next().unwrap_or_default();
            target.extend(
                list.split(',')
                    .map(str::trim)
                    .filter(|item| !item.is_empty())
                    .map(str::to_owned),
            );
        } else if value.is_empty() {
            while let Some(next) = lines.next_if(|l| l.trim_start().starts_with('-')) {
                let item = next.trim_start()[1..].trim();
                if !item.is_empty() {
                    target.push(item.to_owned());
                }
            }
        }
    }
    Some(meta)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_ok(source: &str) -> Metadata {
        parse(source).expect("frontmatter")
    }

    #[test]
    fn sequences() {
        let meta = parse_ok("/*---\nincludes: [a.js, b.js]\nflags: [onlyStrict]\n---*/");
        assert_eq!(meta.includes, ["a.js", "b.js"]);
        assert!(meta.has_flag("onlyStrict"));

        let meta = parse_ok("/*---\nflags:\n  - noStrict\n  - raw\nfeatures: []\n---*/");
        assert_eq!(meta.flags, ["noStrict", "raw"]);
        assert!(meta.features.is_empty());

        let meta = parse_ok("/*---\ndescription: |\n  flags: [module]\n---*/");
        assert!(meta.flags.is_empty());
    }

    #[test]
    fn negative() {
        let meta = parse_ok("/*---\nnegative:\n  phase: parse\n  type: SyntaxError\n---*/");
        let negative = meta.negative.expect("negative");
        assert_eq!(negative.phase, Phase::Parse);
        assert_eq!(negative.error_type, "SyntaxError");

        let meta = parse_ok(
            "/*---\nnegative:\n  type: TypeError\n  phase: runtime\nflags: [async]\n---*/",
        );
        assert_eq!(
            meta.negative.as_ref().expect("negative").phase,
            Phase::Runtime
        );
        assert!(meta.has_flag("async"));

        assert!(parse("/*---\nnegative:\n  phase: early\n  type: SyntaxError\n---*/").is_none());
    }

    #[test]
    fn missing_frontmatter() {
        assert!(parse("var x = 1;").is_none());
    }
}
