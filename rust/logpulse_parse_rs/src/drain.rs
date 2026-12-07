//! Exact Rust port of Drain3 (`drain3.drain.Drain`) plus LogPulse's cached `DrainParser`.
//!
//! Tokens are interned into compact `u32` IDs (`PARAM_ID = 0` for `<*>`) so prefix-tree
//! traversal and `fast_match` operate on integer slices with zero per-lookup allocations,
//! while preserving Drain3's exact matching, tie-breaking, and template generalization rules.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::masking::{Masker, PLACEHOLDER};

pub const EMPTY_MESSAGE: &str = "<empty>";
const PARAM_ID: u32 = 0;

/// Cap raw-message cache to bound memory on high-cardinality logs (e.g. OpenStack).
/// Capping `_raw_cache` never changes `hits`, `lookups`, `cache_hit_rate`, or cluster IDs,
/// because any evicted raw message still hits the exact `masked_cache`.
const MAX_RAW_CACHE_ENTRIES: usize = 250_000;

#[derive(Debug, Clone)]
pub struct TokenInterner {
    to_id: FxHashMap<String, u32>,
    to_str: Vec<String>,
    has_digit: Vec<bool>,
}

impl TokenInterner {
    pub fn new(param_str: &str) -> Self {
        let mut to_id = FxHashMap::default();
        to_id.insert(param_str.to_string(), PARAM_ID);
        Self {
            to_id,
            to_str: vec![param_str.to_string()],
            has_digit: vec![token_has_numbers(param_str)],
        }
    }

    #[inline]
    pub fn get(&self, s: &str) -> Option<u32> {
        self.to_id.get(s).copied()
    }

    #[inline]
    pub fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.to_id.get(s) {
            return id;
        }
        let id = self.to_str.len() as u32;
        self.to_str.push(s.to_string());
        self.has_digit.push(token_has_numbers(s));
        self.to_id.insert(s.to_string(), id);
        id
    }

    #[inline]
    pub fn resolve(&self, id: u32) -> &str {
        &self.to_str[id as usize]
    }

    #[inline]
    pub fn token_has_numbers(&self, id: u32) -> bool {
        self.has_digit[id as usize]
    }
}

#[inline]
fn token_has_numbers(s: &str) -> bool {
    if s.is_ascii() {
        s.as_bytes().iter().any(|b| b.is_ascii_digit())
    } else {
        s.chars().any(|c| c.is_numeric())
    }
}

#[derive(Debug, Clone)]
pub struct LogCluster {
    pub cluster_id: i32,
    pub tokens: Vec<u32>,
    pub size: u64,
}

#[derive(Debug, Default, Clone)]
struct Node {
    children: FxHashMap<u32, Node>,
    cluster_ids: Vec<i32>,
}

#[derive(Debug, Clone)]
pub struct Drain {
    pub depth: usize,
    pub max_node_depth: usize,
    pub sim_th: f64,
    pub max_children: usize,
    pub param_str: String,
    pub parametrize_numeric_tokens: bool,
    interner: TokenInterner,
    root_by_len: FxHashMap<usize, Node>,
    /// 1-based cluster ID -> index (`cluster_id - 1`) in `clusters`.
    clusters: Vec<LogCluster>,
    /// Scratch buffer reused across `add_log_message` calls to avoid per-call allocation.
    token_buf: Vec<u32>,
}

impl Drain {
    pub fn new(depth: usize, sim_th: f64, max_children: usize) -> Result<Self, String> {
        if depth < 3 {
            return Err("depth argument must be at least 3".to_string());
        }
        Ok(Self {
            depth,
            max_node_depth: depth - 2,
            sim_th,
            max_children,
            param_str: PLACEHOLDER.to_string(),
            parametrize_numeric_tokens: true,
            interner: TokenInterner::new(PLACEHOLDER),
            root_by_len: FxHashMap::default(),
            clusters: Vec::new(),
            token_buf: Vec::with_capacity(64),
        })
    }

    pub fn add_log_message(&mut self, content: &str) -> i32 {
        self.token_buf.clear();
        for tok in content.split_whitespace() {
            let id = self.interner.intern(tok);
            self.token_buf.push(id);
        }

        let matched_id = self.tree_search(&self.token_buf, self.sim_th, false);

        if let Some(cid) = matched_id {
            let cluster = &mut self.clusters[(cid - 1) as usize];
            for (slot, &tok) in cluster.tokens.iter_mut().zip(self.token_buf.iter()) {
                if *slot != tok {
                    *slot = PARAM_ID;
                }
            }
            cluster.size += 1;
            cid
        } else {
            let cid = (self.clusters.len() + 1) as i32;
            let tokens = self.token_buf.clone();
            let cluster = LogCluster {
                cluster_id: cid,
                tokens,
                size: 1,
            };
            self.clusters.push(cluster);
            self.add_seq_to_prefix_tree(cid);
            cid
        }
    }

    fn tree_search(&self, tokens: &[u32], sim_th: f64, include_params: bool) -> Option<i32> {
        let token_count = tokens.len();
        let mut cur_node = self.root_by_len.get(&token_count)?;

        if token_count == 0 {
            return cur_node.cluster_ids.first().copied();
        }

        let mut cur_node_depth = 1usize;
        for &tok in tokens {
            if cur_node_depth >= self.max_node_depth {
                break;
            }
            if cur_node_depth == token_count {
                break;
            }
            if let Some(next) = cur_node.children.get(&tok) {
                cur_node = next;
            } else if let Some(next) = cur_node.children.get(&PARAM_ID) {
                cur_node = next;
            } else {
                return None;
            }
            cur_node_depth += 1;
        }

        self.fast_match(&cur_node.cluster_ids, tokens, sim_th, include_params)
    }

    fn add_seq_to_prefix_tree(&mut self, cluster_id: i32) {
        let tokens = &self.clusters[(cluster_id - 1) as usize].tokens;
        let token_count = tokens.len();
        let max_node_depth = self.max_node_depth;
        let max_children = self.max_children;
        let parametrize_numeric = self.parametrize_numeric_tokens;

        let cur_node = self.root_by_len.entry(token_count).or_default();
        if token_count == 0 {
            cur_node.cluster_ids.clear();
            cur_node.cluster_ids.push(cluster_id);
            return;
        }

        let mut node = cur_node;
        let mut current_depth = 1usize;
        for &tok in tokens {
            if current_depth >= max_node_depth || current_depth >= token_count {
                node.cluster_ids.push(cluster_id);
                break;
            }

            if !node.children.contains_key(&tok) {
                if parametrize_numeric && self.interner.token_has_numbers(tok) {
                    node = node.children.entry(PARAM_ID).or_default();
                } else if node.children.contains_key(&PARAM_ID) {
                    if node.children.len() < max_children {
                        node = node.children.entry(tok).or_default();
                    } else {
                        node = node.children.get_mut(&PARAM_ID).unwrap();
                    }
                } else if node.children.len() + 1 < max_children {
                    node = node.children.entry(tok).or_default();
                } else if node.children.len() + 1 == max_children {
                    node = node.children.entry(PARAM_ID).or_default();
                } else {
                    node = node.children.get_mut(&PARAM_ID).unwrap();
                }
            } else {
                node = node.children.get_mut(&tok).unwrap();
            }

            current_depth += 1;
        }
    }

    #[inline]
    fn get_seq_distance(seq1: &[u32], seq2: &[u32], include_params: bool) -> (f64, usize) {
        debug_assert_eq!(seq1.len(), seq2.len());
        if seq1.is_empty() {
            return (1.0, 0);
        }
        let mut sim_tokens = 0usize;
        let mut param_count = 0usize;
        for (&t1, &t2) in seq1.iter().zip(seq2.iter()) {
            if t1 == PARAM_ID {
                param_count += 1;
                continue;
            }
            if t1 == t2 {
                sim_tokens += 1;
            }
        }
        if include_params {
            sim_tokens += param_count;
        }
        (sim_tokens as f64 / seq1.len() as f64, param_count)
    }

    fn fast_match(
        &self,
        cluster_ids: &[i32],
        tokens: &[u32],
        sim_th: f64,
        include_params: bool,
    ) -> Option<i32> {
        let mut max_sim = -1.0f64;
        let mut max_param_count: isize = -1;
        let mut max_cluster: Option<i32> = None;

        for &cid in cluster_ids {
            let cluster = &self.clusters[(cid - 1) as usize];
            let (cur_sim, param_count) =
                Self::get_seq_distance(&cluster.tokens, tokens, include_params);
            let p_isize = param_count as isize;
            if cur_sim > max_sim || (cur_sim == max_sim && p_isize > max_param_count) {
                max_sim = cur_sim;
                max_param_count = p_isize;
                max_cluster = Some(cid);
            }
        }

        if max_sim >= sim_th {
            max_cluster
        } else {
            None
        }
    }

    pub fn templates(&self) -> HashMap<i32, String> {
        let mut map = HashMap::with_capacity(self.clusters.len());
        for c in &self.clusters {
            let mut text = String::new();
            for (idx, &tid) in c.tokens.iter().enumerate() {
                if idx > 0 {
                    text.push(' ');
                }
                text.push_str(self.interner.resolve(tid));
            }
            map.insert(c.cluster_id, text);
        }
        map
    }

    pub fn template_vec(&self) -> Vec<(i32, String)> {
        let mut out = Vec::with_capacity(self.clusters.len());
        for c in &self.clusters {
            let mut text = String::new();
            for (idx, &tid) in c.tokens.iter().enumerate() {
                if idx > 0 {
                    text.push(' ');
                }
                text.push_str(self.interner.resolve(tid));
            }
            out.push((c.cluster_id, text));
        }
        out
    }

    pub fn num_clusters(&self) -> usize {
        self.clusters.len()
    }

    pub fn save_state(&self, path: &Path) -> Result<(), String> {
        #[derive(Serialize, Deserialize)]
        struct ClusterSnapshot {
            cluster_id: i32,
            template: String,
            size: u64,
        }
        #[derive(Serialize, Deserialize)]
        struct DrainSnapshot {
            format: &'static str,
            depth: usize,
            sim_th: f64,
            max_children: usize,
            clusters: Vec<ClusterSnapshot>,
        }

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
        }

        let clusters = self
            .clusters
            .iter()
            .map(|c| {
                let mut template = String::new();
                for (i, &tid) in c.tokens.iter().enumerate() {
                    if i > 0 {
                        template.push(' ');
                    }
                    template.push_str(self.interner.resolve(tid));
                }
                ClusterSnapshot {
                    cluster_id: c.cluster_id,
                    template,
                    size: c.size,
                }
            })
            .collect();

        let snap = DrainSnapshot {
            format: "logpulse_drain_rs_v1",
            depth: self.depth,
            sim_th: self.sim_th,
            max_children: self.max_children,
            clusters,
        };

        let json_bytes =
            serde_json::to_vec(&snap).map_err(|e| format!("failed to serialize drain state: {e}"))?;
        let file = File::create(path)
            .map_err(|e| format!("failed to create {}: {e}", path.display()))?;
        let mut encoder = ZlibEncoder::new(file, Compression::default());
        encoder
            .write_all(&json_bytes)
            .map_err(|e| format!("failed to write compressed drain state: {e}"))?;
        encoder
            .finish()
            .map_err(|e| format!("failed to finish compressed drain state: {e}"))?;
        Ok(())
    }
}

pub struct CachedDrainParser {
    pub drain: Drain,
    pub masker: Masker,
    pub masked_cache: FxHashMap<String, i32>,
    pub raw_cache: FxHashMap<String, i32>,
    pub hits: u64,
    pub lookups: u64,
}

impl CachedDrainParser {
    pub fn new(
        depth: usize,
        sim_th: f64,
        max_children: usize,
        masker: Masker,
    ) -> Result<Self, String> {
        Ok(Self {
            drain: Drain::new(depth, sim_th, max_children)?,
            masker,
            masked_cache: FxHashMap::default(),
            raw_cache: FxHashMap::default(),
            hits: 0,
            lookups: 0,
        })
    }

    #[inline]
    pub fn add(&mut self, message: &str) -> i32 {
        self.lookups += 1;
        if let Some(&cid) = self.raw_cache.get(message) {
            self.hits += 1;
            return cid;
        }
        let masked_cow = self.masker.mask(message);
        let trimmed = masked_cow.trim();
        let key = if trimmed.is_empty() {
            EMPTY_MESSAGE
        } else {
            trimmed
        };
        let cid = if let Some(&cid) = self.masked_cache.get(key) {
            self.hits += 1;
            cid
        } else {
            let cid = self.drain.add_log_message(key);
            self.masked_cache.insert(key.to_string(), cid);
            cid
        };
        if self.raw_cache.len() < MAX_RAW_CACHE_ENTRIES {
            self.raw_cache.insert(message.to_string(), cid);
        }
        cid
    }

    /// Feed a pre-masked & already-trimmed message (used by parallel batch pipeline).
    #[inline]
    pub fn add_premasked(&mut self, masked_key: &str) -> i32 {
        self.lookups += 1;
        if let Some(&cid) = self.masked_cache.get(masked_key) {
            self.hits += 1;
            cid
        } else {
            let cid = self.drain.add_log_message(masked_key);
            self.masked_cache.insert(masked_key.to_string(), cid);
            cid
        }
    }

    #[inline]
    pub fn cache_hit_rate(&self) -> f64 {
        if self.lookups == 0 {
            0.0
        } else {
            self.hits as f64 / self.lookups as f64
        }
    }
}

#[inline]
pub fn variable_positions(template: &str) -> Vec<usize> {
    template
        .split_whitespace()
        .enumerate()
        .filter_map(|(i, tok)| if tok.contains(PLACEHOLDER) { Some(i) } else { None })
        .collect()
}

/// Extract original tokens at the sorted `positions` in a single linear pass over `message`.
#[inline]
pub fn extract_params_into<'a>(message: &'a str, positions: &[usize], out: &mut Vec<&'a str>) {
    out.clear();
    if positions.is_empty() {
        return;
    }
    let mut pos_idx = 0usize;
    let mut target = positions[0];
    for (tok_idx, tok) in message.split_whitespace().enumerate() {
        if tok_idx == target {
            out.push(tok);
            pos_idx += 1;
            if pos_idx == positions.len() {
                break;
            }
            target = positions[pos_idx];
        }
    }
}

#[inline]
pub fn extract_params(message: &str, positions: &[usize]) -> Vec<String> {
    if positions.is_empty() {
        return Vec::new();
    }
    let mut slices = Vec::with_capacity(positions.len());
    extract_params_into(message, positions, &mut slices);
    slices.into_iter().map(|s| s.to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_repeats_and_empty() {
        let mut parser = CachedDrainParser::new(4, 0.7, 100, Masker::default_masks()).unwrap();
        let mut ids = Vec::new();
        for i in 0..10 {
            ids.push(parser.add(&format!("generating core.{i}")));
        }
        assert!(ids.iter().all(|&id| id == ids[0]));
        assert_eq!(parser.masked_cache.len(), 1);
        assert!((parser.cache_hit_rate() - 0.9).abs() < 1e-12);
        assert_eq!(parser.drain.templates()[&ids[0]], "generating core.<*>");

        let mut p2 = CachedDrainParser::new(4, 0.7, 100, Masker::default_masks()).unwrap();
        let eid = p2.add("");
        assert_eq!(p2.drain.templates()[&eid], "<empty>");
    }

    #[test]
    fn test_extract_params() {
        let pos = variable_positions("took <*> seconds on <*>");
        assert_eq!(pos, vec![1, 4]);
        assert_eq!(
            extract_params("took 19.84 seconds on 10.0.0.1", &pos),
            vec!["19.84", "10.0.0.1"]
        );
    }
}
