//! Ordered masking applied before Drain template mining.
//!
//! For LogPulse's default 8 mask rules (`DEFAULT_MASKS`), we use exact single-pass
//! ASCII byte scanners that preserve Python `re.sub` semantics (including lookarounds
//! and backtracking) while avoiding regex engine overhead. Any non-ASCII message or
//! custom rule list transparently falls back to `fancy_regex::Regex`.

use std::borrow::Cow;

use fancy_regex::Regex;

pub const PLACEHOLDER: &str = "<*>";

pub const DEFAULT_MASK_PATTERNS: &[(&str, &str)] = &[
    (
        "bgl_location",
        r"\bR\d{2}-M[0-9A-F](?:-[A-Z0-9]{1,3})?(?:-[A-Z])?(?::J\d{2}(?:-U\d{2})?)?\b",
    ),
    (
        "request_id",
        r"\breq-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    ),
    (
        "uuid",
        r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    ),
    (
        "ipv4",
        r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:,(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?)*(?![\d.]*\d)",
    ),
    (
        "hex",
        r"\b0[xX][0-9a-fA-F]+\b|\b[0-9a-f]{32,}\b|\b(?=[a-f]*\d)[0-9a-f]{8}\b",
    ),
    (
        "path",
        r"(?<![\w*>])/(?:[\w.\-+%=:@]|<\*>)+(?:/(?:[\w.\-+%=:@?&]|<\*>)*)*",
    ),
    (
        "size",
        r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?=[KMGT]i?B(?![A-Za-z0-9]))",
    ),
    (
        "number",
        r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])",
    ),
];

#[derive(Clone)]
pub struct Masker {
    use_fast_default: bool,
    regex_rules: Vec<(String, Regex)>,
}

impl Masker {
    pub fn default_masks() -> Self {
        let regex_rules = DEFAULT_MASK_PATTERNS
            .iter()
            .map(|(name, pat)| {
                (
                    (*name).to_string(),
                    Regex::new(pat).expect("default mask regex must compile"),
                )
            })
            .collect();
        Self {
            use_fast_default: true,
            regex_rules,
        }
    }

    pub fn from_rules(rules: &[(String, String)]) -> Result<Self, String> {
        let is_default = rules.len() == DEFAULT_MASK_PATTERNS.len()
            && rules
                .iter()
                .zip(DEFAULT_MASK_PATTERNS.iter())
                .all(|((_, p1), (_, p2))| p1 == p2);
        let mut regex_rules = Vec::with_capacity(rules.len());
        for (name, pat) in rules {
            let compiled = Regex::new(pat)
                .map_err(|e| format!("failed to compile mask rule '{name}': {e}"))?;
            regex_rules.push((name.clone(), compiled));
        }
        Ok(Self {
            use_fast_default: is_default,
            regex_rules,
        })
    }

    #[inline]
    pub fn mask<'a>(&self, message: &'a str) -> Cow<'a, str> {
        if self.use_fast_default && message.is_ascii() {
            mask_default_ascii(message)
        } else {
            self.mask_with_regex(message)
        }
    }

    fn mask_with_regex<'a>(&self, message: &'a str) -> Cow<'a, str> {
        let mut cur: Cow<'a, str> = Cow::Borrowed(message);
        for (_, re) in &self.regex_rules {
            let replaced = replace_all_fancy(re, cur.as_ref());
            if let Cow::Owned(s) = replaced {
                cur = Cow::Owned(s);
            }
        }
        cur
    }
}

fn replace_all_fancy<'a>(re: &Regex, text: &'a str) -> Cow<'a, str> {
    let mut iter = re.find_iter(text);
    let first = match iter.next() {
        Some(Ok(m)) => m,
        _ => return Cow::Borrowed(text),
    };
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    out.push_str(&text[last..first.start()]);
    out.push_str(PLACEHOLDER);
    last = first.end();
    for m in iter.flatten() {
        out.push_str(&text[last..m.start()]);
        out.push_str(PLACEHOLDER);
        last = m.end();
    }
    out.push_str(&text[last..]);
    Cow::Owned(out)
}

#[inline]
fn is_ascii_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_upper_hex(b: u8) -> bool {
    b.is_ascii_digit() || (b'A'..=b'F').contains(&b)
}

#[inline]
fn is_lower_hex(b: u8) -> bool {
    b.is_ascii_digit() || (b'a'..=b'f').contains(&b)
}

#[inline]
fn is_upper_alnum(b: u8) -> bool {
    b.is_ascii_digit() || b.is_ascii_uppercase()
}

/// Apply all 8 default masks in exact order on an ASCII string.
pub fn mask_default_ascii<'a>(message: &'a str) -> Cow<'a, str> {
    let mut cur: Cow<'a, str> = Cow::Borrowed(message);

    // 1. bgl_location
    if let Cow::Owned(s) = apply_bgl_location(cur.as_ref()) {
        cur = Cow::Owned(s);
    }
    // 2. request_id
    if let Cow::Owned(s) = apply_request_id(cur.as_ref()) {
        cur = Cow::Owned(s);
    }
    // 3. uuid
    if let Cow::Owned(s) = apply_uuid(cur.as_ref()) {
        cur = Cow::Owned(s);
    }
    // 4. ipv4
    if let Cow::Owned(s) = apply_ipv4(cur.as_ref()) {
        cur = Cow::Owned(s);
    }
    // 5. hex
    if let Cow::Owned(s) = apply_hex(cur.as_ref()) {
        cur = Cow::Owned(s);
    }
    // 6. path
    if let Cow::Owned(s) = apply_path(cur.as_ref()) {
        cur = Cow::Owned(s);
    }
    // 7. size
    if let Cow::Owned(s) = apply_size(cur.as_ref()) {
        cur = Cow::Owned(s);
    }
    // 8. number
    if let Cow::Owned(s) = apply_number(cur.as_ref()) {
        cur = Cow::Owned(s);
    }

    cur
}

// ---------------------------------------------------------------------------
// 1. bgl_location:
//    \bR\d{2}-M[0-9A-F](?:-[A-Z0-9]{1,3})?(?:-[A-Z])?(?::J\d{2}(?:-U\d{2})?)?\b
// ---------------------------------------------------------------------------
fn match_bgl_location_at(b: &[u8], i: usize) -> Option<usize> {
    let len = b.len();
    if i + 6 > len {
        return None;
    }
    if i > 0 && is_ascii_word(b[i - 1]) {
        return None;
    }
    if b[i] != b'R'
        || !b[i + 1].is_ascii_digit()
        || !b[i + 2].is_ascii_digit()
        || b[i + 3] != b'-'
        || b[i + 4] != b'M'
        || !is_upper_hex(b[i + 5])
    {
        return None;
    }
    let base = i + 6;

    // Try optional Group 1: (?:-[A-Z0-9]{1,3})? in greedy order: len 3, 2, 1, 0
    let mut g1_ends = [0usize; 4];
    let mut g1_count = 0usize;
    if base + 1 < len && b[base] == b'-' {
        let mut max_k = 0usize;
        while max_k < 3 && base + 1 + max_k < len && is_upper_alnum(b[base + 1 + max_k]) {
            max_k += 1;
        }
        for k in (1..=max_k).rev() {
            g1_ends[g1_count] = base + 1 + k;
            g1_count += 1;
        }
    }
    g1_ends[g1_count] = base;
    g1_count += 1;

    for &p1 in &g1_ends[..g1_count] {
        // Try optional Group 2: (?:-[A-Z])? in greedy order: present, absent
        let mut g2_ends = [0usize; 2];
        let mut g2_count = 0usize;
        if p1 + 2 <= len && b[p1] == b'-' && b[p1 + 1].is_ascii_uppercase() {
            g2_ends[g2_count] = p1 + 2;
            g2_count += 1;
        }
        g2_ends[g2_count] = p1;
        g2_count += 1;

        for &p2 in &g2_ends[..g2_count] {
            // Try optional Group 3: (?::J\d{2}(?:-U\d{2})?)?
            if p2 + 4 <= len
                && b[p2] == b':'
                && b[p2 + 1] == b'J'
                && b[p2 + 2].is_ascii_digit()
                && b[p2 + 3].is_ascii_digit()
            {
                let p3_j = p2 + 4;
                if p3_j + 4 <= len
                    && b[p3_j] == b'-'
                    && b[p3_j + 1] == b'U'
                    && b[p3_j + 2].is_ascii_digit()
                    && b[p3_j + 3].is_ascii_digit()
                {
                    let end = p3_j + 4;
                    if end == len || !is_ascii_word(b[end]) {
                        return Some(end);
                    }
                }
                if p3_j == len || !is_ascii_word(b[p3_j]) {
                    return Some(p3_j);
                }
            }
            if p2 == len || !is_ascii_word(b[p2]) {
                return Some(p2);
            }
        }
    }
    None
}

fn apply_bgl_location(s: &str) -> Cow<'_, str> {
    let b = s.as_bytes();
    if b.len() < 6 || !b.contains(&b'R') {
        return Cow::Borrowed(s);
    }
    let mut out: Option<String> = None;
    let mut last = 0usize;
    let mut i = 0usize;
    while i + 6 <= b.len() {
        if b[i] == b'R' {
            if let Some(end) = match_bgl_location_at(b, i) {
                let buf = out.get_or_insert_with(|| String::with_capacity(s.len()));
                buf.push_str(&s[last..i]);
                buf.push_str(PLACEHOLDER);
                last = end;
                i = end;
                continue;
            }
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&s[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(s),
    }
}

// ---------------------------------------------------------------------------
// 2. request_id & 3. uuid
// ---------------------------------------------------------------------------
#[inline]
fn is_uuid_36(b: &[u8]) -> bool {
    if b.len() < 36 {
        return false;
    }
    if b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
        return false;
    }
    b[0..8].iter().all(|c| is_lower_hex(*c))
        && b[9..13].iter().all(|c| is_lower_hex(*c))
        && b[14..18].iter().all(|c| is_lower_hex(*c))
        && b[19..23].iter().all(|c| is_lower_hex(*c))
        && b[24..36].iter().all(|c| is_lower_hex(*c))
}

fn apply_request_id(s: &str) -> Cow<'_, str> {
    let b = s.as_bytes();
    if b.len() < 40 {
        return Cow::Borrowed(s);
    }
    let mut out: Option<String> = None;
    let mut last = 0usize;
    let mut i = 0usize;
    while i + 40 <= b.len() {
        if b[i] == b'r'
            && b[i + 1] == b'e'
            && b[i + 2] == b'q'
            && b[i + 3] == b'-'
            && (i == 0 || !is_ascii_word(b[i - 1]))
            && (i + 40 == b.len() || !is_ascii_word(b[i + 40]))
            && is_uuid_36(&b[i + 4..i + 40])
        {
            let buf = out.get_or_insert_with(|| String::with_capacity(s.len()));
            buf.push_str(&s[last..i]);
            buf.push_str(PLACEHOLDER);
            last = i + 40;
            i += 40;
            continue;
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&s[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(s),
    }
}

fn apply_uuid(s: &str) -> Cow<'_, str> {
    let b = s.as_bytes();
    if b.len() < 36 || !b.contains(&b'-') {
        return Cow::Borrowed(s);
    }
    let mut out: Option<String> = None;
    let mut last = 0usize;
    let mut i = 0usize;
    while i + 36 <= b.len() {
        if b[i + 8] == b'-'
            && b[i + 13] == b'-'
            && (i == 0 || !is_ascii_word(b[i - 1]))
            && (i + 36 == b.len() || !is_ascii_word(b[i + 36]))
            && is_uuid_36(&b[i..i + 36])
        {
            let buf = out.get_or_insert_with(|| String::with_capacity(s.len()));
            buf.push_str(&s[last..i]);
            buf.push_str(PLACEHOLDER);
            last = i + 36;
            i += 36;
            continue;
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&s[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(s),
    }
}

// ---------------------------------------------------------------------------
// 4. ipv4:
//    (?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:,(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?)*(?![\d.]*\d)
// ---------------------------------------------------------------------------
#[inline]
fn ipv4_lookahead_ok(b: &[u8], end: usize) -> bool {
    let mut k = end;
    while k < b.len() {
        let c = b[k];
        if c.is_ascii_digit() {
            return false;
        }
        if c == b'.' {
            k += 1;
        } else {
            return true;
        }
    }
    true
}

/// Parses `(?:\d{1,3}\.){3}\d{1,3}` and optional `(?::\d+)?` starting at `start`.
/// Returns `(ip_end, optional_port_end)`.
#[inline]
fn parse_one_ipv4(b: &[u8], start: usize) -> Option<(usize, Option<usize>)> {
    let len = b.len();
    let mut p = start;
    for _ in 0..3 {
        let d_start = p;
        while p < len && p - d_start < 3 && b[p].is_ascii_digit() {
            p += 1;
        }
        if p == d_start || p >= len || b[p] != b'.' {
            return None;
        }
        p += 1; // consume '.'
    }
    let d_start = p;
    while p < len && p - d_start < 3 && b[p].is_ascii_digit() {
        p += 1;
    }
    if p == d_start {
        return None;
    }
    let ip_end = p;
    let port_end = if p + 1 < len && b[p] == b':' && b[p + 1].is_ascii_digit() {
        let mut q = p + 2;
        while q < len && b[q].is_ascii_digit() {
            q += 1;
        }
        Some(q)
    } else {
        None
    };
    Some((ip_end, port_end))
}

fn match_ipv4_at(b: &[u8], i: usize) -> Option<usize> {
    if i > 0 && (b[i - 1].is_ascii_digit() || b[i - 1] == b'.') {
        return None;
    }
    let (ip_end, port_end) = parse_one_ipv4(b, i)?;
    let mut candidates = [0usize; 32];
    let mut count = 0usize;
    candidates[count] = ip_end;
    count += 1;
    let mut cur_end = ip_end;
    if let Some(pe) = port_end {
        candidates[count] = pe;
        count += 1;
        cur_end = pe;
    }

    // Greedily chain `,ipv4(:port)?`
    // Note: if `,` is followed by another ipv4, append candidates in greedy order.
    let mut extra_candidates: Option<Vec<usize>> = None;
    while cur_end < b.len() && b[cur_end] == b',' {
        if let Some((next_ip, next_port)) = parse_one_ipv4(b, cur_end + 1) {
            if count + 2 <= candidates.len() && extra_candidates.is_none() {
                candidates[count] = next_ip;
                count += 1;
                cur_end = next_ip;
                if let Some(pe) = next_port {
                    candidates[count] = pe;
                    count += 1;
                    cur_end = pe;
                }
            } else {
                let vec = extra_candidates.get_or_insert_with(|| candidates[..count].to_vec());
                vec.push(next_ip);
                cur_end = next_ip;
                if let Some(pe) = next_port {
                    vec.push(pe);
                    cur_end = pe;
                }
            }
        } else {
            break;
        }
    }

    let slice = match &extra_candidates {
        Some(v) => v.as_slice(),
        None => &candidates[..count],
    };
    for &end in slice.iter().rev() {
        if ipv4_lookahead_ok(b, end) {
            return Some(end);
        }
    }
    None
}

fn apply_ipv4(s: &str) -> Cow<'_, str> {
    let b = s.as_bytes();
    if b.len() < 7 || !b.contains(&b'.') {
        return Cow::Borrowed(s);
    }
    let mut out: Option<String> = None;
    let mut last = 0usize;
    let mut i = 0usize;
    while i + 7 <= b.len() {
        if b[i].is_ascii_digit() {
            if let Some(end) = match_ipv4_at(b, i) {
                let buf = out.get_or_insert_with(|| String::with_capacity(s.len()));
                buf.push_str(&s[last..i]);
                buf.push_str(PLACEHOLDER);
                last = end;
                i = end;
                continue;
            }
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&s[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(s),
    }
}

// ---------------------------------------------------------------------------
// 5. hex:
//    \b0[xX][0-9a-fA-F]+\b|\b[0-9a-f]{32,}\b|\b(?=[a-f]*\d)[0-9a-f]{8}\b
// ---------------------------------------------------------------------------
#[inline]
fn is_hex_word(w: &[u8]) -> bool {
    let len = w.len();
    if len >= 3 && w[0] == b'0' && (w[1] == b'x' || w[1] == b'X') {
        if w[2..].iter().all(|c| c.is_ascii_hexdigit()) {
            return true;
        }
    }
    if len >= 32 && w.iter().all(|c| is_lower_hex(*c)) {
        return true;
    }
    if len == 8 && w.iter().all(|c| is_lower_hex(*c)) && w.iter().any(|c| c.is_ascii_digit()) {
        return true;
    }
    false
}

fn apply_hex(s: &str) -> Cow<'_, str> {
    let b = s.as_bytes();
    if b.len() < 3 {
        return Cow::Borrowed(s);
    }
    let mut out: Option<String> = None;
    let mut last = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        if is_ascii_word(b[i]) {
            let start = i;
            i += 1;
            while i < b.len() && is_ascii_word(b[i]) {
                i += 1;
            }
            if is_hex_word(&b[start..i]) {
                let buf = out.get_or_insert_with(|| String::with_capacity(s.len()));
                buf.push_str(&s[last..start]);
                buf.push_str(PLACEHOLDER);
                last = i;
            }
        } else {
            i += 1;
        }
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&s[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(s),
    }
}

// ---------------------------------------------------------------------------
// 6. path:
//    (?<![\w*>])/(?:[\w.\-+%=:@]|<\*>)+(?:/(?:[\w.\-+%=:@?&]|<\*>)*)*
// ---------------------------------------------------------------------------
#[inline]
fn is_path_first_seg_char(c: u8) -> bool {
    is_ascii_word(c) || matches!(c, b'.' | b'-' | b'+' | b'%' | b'=' | b':' | b'@')
}

#[inline]
fn is_path_later_seg_char(c: u8) -> bool {
    is_path_first_seg_char(c) || c == b'?' || c == b'&'
}

fn apply_path(s: &str) -> Cow<'_, str> {
    let b = s.as_bytes();
    if b.len() < 2 || !b.contains(&b'/') {
        return Cow::Borrowed(s);
    }
    let mut out: Option<String> = None;
    let mut last = 0usize;
    let mut i = 0usize;
    while i + 1 < b.len() {
        if b[i] == b'/' {
            let lb_ok = i == 0
                || (!is_ascii_word(b[i - 1]) && b[i - 1] != b'*' && b[i - 1] != b'>');
            if lb_ok {
                let mut p = i + 1;
                let mut first_atoms = 0usize;
                loop {
                    if p < b.len() && is_path_first_seg_char(b[p]) {
                        p += 1;
                        first_atoms += 1;
                    } else if p + 3 <= b.len() && &b[p..p + 3] == b"<*>" {
                        p += 3;
                        first_atoms += 1;
                    } else {
                        break;
                    }
                }
                if first_atoms > 0 {
                    while p < b.len() && b[p] == b'/' {
                        p += 1;
                        loop {
                            if p < b.len() && is_path_later_seg_char(b[p]) {
                                p += 1;
                            } else if p + 3 <= b.len() && &b[p..p + 3] == b"<*>" {
                                p += 3;
                            } else {
                                break;
                            }
                        }
                    }
                    let buf = out.get_or_insert_with(|| String::with_capacity(s.len()));
                    buf.push_str(&s[last..i]);
                    buf.push_str(PLACEHOLDER);
                    last = p;
                    i = p;
                    continue;
                }
            }
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&s[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(s),
    }
}

// ---------------------------------------------------------------------------
// 7. size:
//    (?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?=[KMGT]i?B(?![A-Za-z0-9]))
// ---------------------------------------------------------------------------
fn apply_size(s: &str) -> Cow<'_, str> {
    let b = s.as_bytes();
    if b.len() < 3 || !b.contains(&b'B') {
        return Cow::Borrowed(s);
    }
    let mut out: Option<String> = None;
    let mut last = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        if b[i].is_ascii_digit()
            && (i == 0 || (!is_ascii_word(b[i - 1]) && b[i - 1] != b'.'))
        {
            let mut p = i + 1;
            while p < b.len() && b[p].is_ascii_digit() {
                p += 1;
            }
            if p + 1 < b.len() && b[p] == b'.' && b[p + 1].is_ascii_digit() {
                p += 2;
                while p < b.len() && b[p].is_ascii_digit() {
                    p += 1;
                }
            }
            if p < b.len() && matches!(b[p], b'K' | b'M' | b'G' | b'T') {
                let mut q = p + 1;
                if q < b.len() && b[q] == b'i' {
                    q += 1;
                }
                if q < b.len()
                    && b[q] == b'B'
                    && (q + 1 == b.len() || !b[q + 1].is_ascii_alphanumeric())
                {
                    let buf = out.get_or_insert_with(|| String::with_capacity(s.len()));
                    buf.push_str(&s[last..i]);
                    buf.push_str(PLACEHOLDER);
                    last = p;
                    i = p;
                    continue;
                }
            }
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&s[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(s),
    }
}

// ---------------------------------------------------------------------------
// 8. number:
//    (?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])
// ---------------------------------------------------------------------------
fn apply_number(s: &str) -> Cow<'_, str> {
    let b = s.as_bytes();
    if !b.iter().any(|c| c.is_ascii_digit()) {
        return Cow::Borrowed(s);
    }
    let mut out: Option<String> = None;
    let mut last = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if (c.is_ascii_digit() || c == b'-' || c == b'+')
            && (i == 0 || !is_ascii_word(b[i - 1]))
        {
            let mut p = i;
            if c == b'-' || c == b'+' {
                p += 1;
            }
            if p < b.len() && b[p].is_ascii_digit() {
                p += 1;
                while p < b.len() && b[p].is_ascii_digit() {
                    p += 1;
                }
                let int_end = p;
                let mut match_end: Option<usize> = None;
                if p + 1 < b.len() && b[p] == b'.' && b[p + 1].is_ascii_digit() {
                    p += 2;
                    while p < b.len() && b[p].is_ascii_digit() {
                        p += 1;
                    }
                    if p == b.len() || !is_ascii_word(b[p]) {
                        match_end = Some(p);
                    } else {
                        // Backtrack optional `.\d+`: next byte at `int_end` is `.`,
                        // which is not in `[A-Za-z0-9_]`, so `int_end` matches.
                        match_end = Some(int_end);
                    }
                } else if int_end == b.len() || !is_ascii_word(b[int_end]) {
                    match_end = Some(int_end);
                }

                if let Some(end) = match_end {
                    let buf = out.get_or_insert_with(|| String::with_capacity(s.len()));
                    buf.push_str(&s[last..i]);
                    buf.push_str(PLACEHOLDER);
                    last = end;
                    i = end;
                    continue;
                }
            }
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&s[last..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_masks_cases() {
        let m = Masker::default_masks();
        let uuid = "544fd51c-4edc-4780-baae-ba1d80a0acfc";
        let cases = [
            ("link R23-M1-N8-I:J18-U11 down", "link <*> down"),
            ("midplane R23-M1 restarting", "midplane <*> restarting"),
            (
                &format!("for instance {uuid}"),
                "for instance <*>",
            ),
            (&format!("[req-{uuid} done]"), "[<*> done]"),
            ("from 10.11.10.1 ok", "from <*> ok"),
            ("to 172.16.96.116:33569 closed", "to <*> closed"),
            ("via 10.11.21.122,10.11.10.1 ok", "via <*> ok"),
            ("iar 0x00544eb8 dear 0X1F", "iar <*> dear <*>"),
            ("tenant 54fadb412c4e40cdbaed9335e4c35a9e", "tenant <*>"),
            (
                "error loading /g/g90/glosli/prog.exe now",
                "error loading <*> now",
            ),
            (&format!("GET /v2/{uuid}/servers ok"), "GET <*> ok"),
            (
                "used_ram=2560MB used_disk=20GB",
                "used_ram=<*>MB used_disk=<*>GB",
            ),
            ("took 19.84 seconds, 3 times", "took <*> seconds, <*> times"),
            ("core.275 and E55 rank 0", "core.<*> and E55 rank <*>"),
            (
                "instruction cache parity error",
                "instruction cache parity error",
            ),
            // Tricky edge cases
            ("val 123.45abc end", "val <*>.45abc end"),
            ("ip 1.2.3.4:80.5 end", "ip <*>:<*> end"),
            ("ip 1.2.3.4,5.6.7.8.9 end", "ip <*>,<*>.<*>.<*> end"),
            ("loc R00-M0-ABCD ok", "loc <*>-ABCD ok"),
            ("hex deadbeef 12345678 abcd1234", "hex deadbeef <*> <*>"),
        ];
        for (input, expected) in cases {
            let fast = m.mask(input);
            let regex = m.mask_with_regex(input);
            assert_eq!(fast.as_ref(), regex.as_ref(), "fast != regex on {input:?}");
            assert_eq!(fast.as_ref(), expected, "mismatch on {input:?}");
        }
    }
}
