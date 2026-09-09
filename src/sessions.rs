use anyhow::Result;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::claude::{ExtractedConcept, LlmClient};
use crate::config;
use crate::embeddings;
use crate::graph::{
    self, BashCall, EnrichmentInputs, EnrichmentTurn, FileTouch, Reflection, Session,
    SessionAggregates, ToolCallRecord, ToolResultBackfill, Turn,
};

fn safe_truncate(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct SessionsState {
    dirs: HashMap<String, DirState>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct DirState {
    index_mtime: Option<u64>,
    sessions: HashMap<String, u64>,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct SessionsIndex {
    entries: Vec<SessionsIndexEntry>,
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct SessionsIndexEntry {
    session_id: String,
    #[serde(default)]
    first_prompt: Option<String>,
    #[serde(default)]
    summary: Option<String>,
    #[serde(default)]
    message_count: Option<i64>,
    #[serde(default)]
    created: Option<String>,
    #[serde(default)]
    modified: Option<String>,
    #[serde(default)]
    git_branch: Option<String>,
    #[serde(default)]
    project_path: Option<String>,
    #[serde(default)]
    is_sidechain: Option<bool>,
    #[serde(default)]
    file_mtime: Option<u64>,
}

fn get_state_path() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".c0/sessions-state.json")
}

fn load_state() -> SessionsState {
    let path = get_state_path();
    if let Ok(content) = std::fs::read_to_string(&path) {
        serde_json::from_str(&content).unwrap_or_else(|_| SessionsState {
            dirs: HashMap::new(),
        })
    } else {
        SessionsState {
            dirs: HashMap::new(),
        }
    }
}

fn save_state(state: &SessionsState) -> Result<()> {
    let path = get_state_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let content = serde_json::to_string_pretty(state)?;
    std::fs::write(path, content)?;
    Ok(())
}

fn get_projects_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".claude/projects")
}

fn resolve_encoded_segments(base: &Path, segments: &[&str]) -> Option<PathBuf> {
    if segments.is_empty() {
        return Some(base.to_path_buf());
    }
    for take in (1..=segments.len()).rev() {
        let component = segments[..take].join("-");
        let candidate = base.join(&component);
        if candidate.is_dir()
            && let Some(resolved) = resolve_encoded_segments(&candidate, &segments[take..])
        {
            return Some(resolved);
        }
    }
    None
}

fn decode_project_dir(dir_name: &str) -> Option<PathBuf> {
    let trimmed = dir_name.strip_prefix('-')?;
    if trimmed.is_empty() {
        return None;
    }
    let segments: Vec<&str> = trimmed.split('-').collect();
    resolve_encoded_segments(Path::new("/"), &segments)
}

fn namespace_from_config_chain(path: &Path) -> Option<String> {
    let mut dir = Some(path);
    while let Some(current) = dir {
        let config_file = current.join(".c0/config.toml");
        if let Ok(content) = std::fs::read_to_string(&config_file)
            && let Ok(config) = toml::from_str::<toml::Value>(&content)
            && let Some(ns) = config.get("namespace").and_then(|v| v.as_str())
        {
            return Some(ns.to_string());
        }
        dir = current.parent();
    }
    None
}

/// Derive a namespace from a real filesystem path: honour the nearest
/// `.c0/config.toml` in the ancestry, map `$HOME` to `global`, else use the
/// leaf folder name. Shared by the Claude Code and Hermes ingest paths so both
/// harnesses resolve namespaces identically.
fn namespace_for_path(path: &Path) -> String {
    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("/home"));

    if let Some(ns) = namespace_from_config_chain(path) {
        return ns;
    }

    if path == home {
        return "global".to_string();
    }

    path.file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("global")
        .to_string()
}

fn derive_namespace(dir_name: &str) -> String {
    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("/home"));

    let Some(path) = decode_project_dir(dir_name) else {
        let fallback = PathBuf::from(dir_name.replace('-', "/"));
        if fallback == home {
            return "global".to_string();
        }
        return fallback
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("global")
            .to_string();
    };

    namespace_for_path(&path)
}

/// Choose the destination namespace for one extracted concept under per-topic
/// routing.
///
/// - `topic`: the classifier's sanitized topic label (already lowercase
///   kebab-case) or `None` when the model gave nothing usable.
/// - `source`: the folder-derived namespace for the whole session/document —
///   the legacy destination and the fallback here.
/// - `allowed`: the controlled set the concept may be routed into — the
///   session's OWN namespace ancestry (self + parent chain + `global`) plus the
///   configured `[extraction.routing] known_namespaces` allow-list. This set
///   NEVER contains a peer project's namespace.
///
/// Ancestry-scoped routing (Doug's #74 review). A topic only means "which of
/// *my* ancestor buckets does this belong in":
/// - No topic → route to `source`.
/// - Topic matches an allowed namespace (case-insensitive) → that namespace.
/// - Topic matches nothing in `allowed` → route to `source`.
///
/// A topic naming a namespace outside `allowed` (e.g. a peer project the
/// conversation drifted onto) can never route there — cross-project writes are
/// impossible by construction, not merely discouraged by the prompt.
fn route_namespace(topic: Option<&str>, source: &str, allowed: &[String]) -> String {
    let Some(topic) = topic.map(str::trim).filter(|t| !t.is_empty()) else {
        return source.to_string();
    };

    allowed
        .iter()
        .find(|ns| ns.eq_ignore_ascii_case(topic))
        .cloned()
        .unwrap_or_else(|| source.to_string())
}

fn file_mtime_ms(path: &PathBuf) -> Option<u64> {
    std::fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .map(|t| {
            t.duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64
        })
}

fn parse_first_prompt_from_jsonl(path: &PathBuf) -> Option<String> {
    let file = std::fs::File::open(path).ok()?;
    let reader = std::io::BufReader::new(file);
    use std::io::BufRead;

    for line in reader.lines().take(20) {
        let line = line.ok()?;
        if let Ok(obj) = serde_json::from_str::<serde_json::Value>(&line) {
            if obj.get("type").and_then(|t| t.as_str()) == Some("user") {
                if let Some(msg) = obj.get("message") {
                    if let Some(content) = msg.get("content").and_then(|c| c.as_str()) {
                        let truncated = if content.len() > 500 {
                            format!("{}...", safe_truncate(content, 500))
                        } else {
                            content.to_string()
                        };
                        return Some(truncated);
                    }
                    if let Some(content_arr) = msg.get("content").and_then(|c| c.as_array()) {
                        for block in content_arr {
                            if block.get("type").and_then(|t| t.as_str()) == Some("text") {
                                if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                                    let truncated = if text.len() > 500 {
                                        format!("{}...", safe_truncate(text, 500))
                                    } else {
                                        text.to_string()
                                    };
                                    return Some(truncated);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn parse_session_metadata_from_jsonl(
    path: &PathBuf,
) -> Option<(String, Option<String>, Option<bool>)> {
    let file = std::fs::File::open(path).ok()?;
    let reader = std::io::BufReader::new(file);
    use std::io::BufRead;

    let mut cwd = None;
    let mut git_branch = None;
    let mut is_sidechain = None;

    for line in reader.lines().take(10) {
        let line = line.ok()?;
        if let Ok(obj) = serde_json::from_str::<serde_json::Value>(&line) {
            if cwd.is_none() {
                if let Some(c) = obj.get("cwd").and_then(|v| v.as_str()) {
                    cwd = Some(c.to_string());
                }
            }
            if git_branch.is_none() {
                if let Some(b) = obj.get("gitBranch").and_then(|v| v.as_str()) {
                    if !b.is_empty() {
                        git_branch = Some(b.to_string());
                    }
                }
            }
            if is_sidechain.is_none() {
                if let Some(sc) = obj.get("isSidechain").and_then(|v| v.as_bool()) {
                    is_sidechain = Some(sc);
                }
            }
            if cwd.is_some() && git_branch.is_some() {
                break;
            }
        }
    }

    cwd.map(|c| (c, git_branch, is_sidechain))
}

pub async fn index_sessions() -> Result<()> {
    let projects_dir = get_projects_dir();
    if !projects_dir.exists() {
        println!("No Claude projects directory found.");
        return Ok(());
    }

    let semantic_config = config::SemanticConfig::load();
    let ollama_client = embeddings::OllamaClient::from_config(&semantic_config);

    let graph_conn = graph::connect().await?;
    let mut state = load_state();
    let mut indexed = 0u32;
    let mut skipped = 0u32;

    let entries: Vec<_> = std::fs::read_dir(&projects_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|ft| ft.is_dir()).unwrap_or(false))
        .collect();

    for entry in &entries {
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let dir_path = entry.path();
        let namespace = derive_namespace(&dir_name);

        let index_path = dir_path.join("sessions-index.json");
        let dir_state = state
            .dirs
            .entry(dir_name.clone())
            .or_insert_with(|| DirState {
                index_mtime: None,
                sessions: HashMap::new(),
            });

        let mut indexed_ids: std::collections::HashSet<String> = std::collections::HashSet::new();

        if index_path.exists() {
            let current_mtime = file_mtime_ms(&index_path);
            let index_unchanged = dir_state.index_mtime == current_mtime && current_mtime.is_some();

            if let Ok(content) = std::fs::read_to_string(&index_path) {
                if let Ok(index) = serde_json::from_str::<SessionsIndex>(&content) {
                    for entry in &index.entries {
                        indexed_ids.insert(entry.session_id.clone());

                        let stored_mtime = dir_state.sessions.get(&entry.session_id).copied();
                        let entry_mtime = entry.file_mtime;

                        if stored_mtime == entry_mtime && entry_mtime.is_some() {
                            skipped += 1;
                            continue;
                        }

                        if index_unchanged {
                            skipped += 1;
                            continue;
                        }

                        let first_prompt = entry
                            .first_prompt
                            .as_deref()
                            .unwrap_or("No prompt")
                            .to_string();
                        let cwd = entry.project_path.as_deref().unwrap_or("").to_string();

                        let session = Session {
                            session_id: entry.session_id.clone(),
                            slug: None,
                            cwd,
                            namespace: namespace.clone(),
                            first_prompt: first_prompt.clone(),
                            summary: entry.summary.clone(),
                            git_branch: entry.git_branch.clone().filter(|b| !b.is_empty()),
                            created_at: entry.created.clone().unwrap_or_default(),
                            ended_at: entry.modified.clone(),
                            message_count: entry.message_count,
                            is_sidechain: entry.is_sidechain.unwrap_or(false),
                        };

                        let embed_text = format!(
                            "{} {}",
                            first_prompt,
                            entry.summary.as_deref().unwrap_or("")
                        );

                        let embedding = if let Some(ref client) = ollama_client {
                            client.embed(&embed_text).await.ok()
                        } else {
                            None
                        };

                        graph::add_session(&graph_conn, &session, embedding.as_deref()).await?;

                        if let Some(mtime) = entry_mtime {
                            dir_state.sessions.insert(entry.session_id.clone(), mtime);
                        }
                        indexed += 1;
                    }

                    dir_state.index_mtime = current_mtime;
                }
            }
        }

        let jsonl_files: Vec<_> = std::fs::read_dir(&dir_path)?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|ext| ext.to_str()) == Some("jsonl"))
            .collect();

        for jsonl_entry in &jsonl_files {
            let jsonl_path = jsonl_entry.path();
            let session_id = jsonl_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();

            if session_id.is_empty() || indexed_ids.contains(&session_id) {
                continue;
            }

            let current_mtime = file_mtime_ms(&jsonl_path);
            let stored_mtime = dir_state.sessions.get(&session_id).copied();

            if stored_mtime == current_mtime && current_mtime.is_some() {
                skipped += 1;
                continue;
            }

            let first_prompt = parse_first_prompt_from_jsonl(&jsonl_path)
                .unwrap_or_else(|| "No prompt".to_string());

            let (cwd, git_branch, is_sidechain) = parse_session_metadata_from_jsonl(&jsonl_path)
                .unwrap_or_else(|| (String::new(), None, None));

            let created_at = std::fs::metadata(&jsonl_path)
                .ok()
                .and_then(|m| m.created().ok())
                .map(|t| {
                    let dt: chrono::DateTime<chrono::Utc> = t.into();
                    dt.to_rfc3339()
                })
                .unwrap_or_default();

            let session = Session {
                session_id: session_id.clone(),
                slug: None,
                cwd,
                namespace: namespace.clone(),
                first_prompt: first_prompt.clone(),
                summary: None,
                git_branch,
                created_at,
                ended_at: None,
                message_count: None,
                is_sidechain: is_sidechain.unwrap_or(false),
            };

            let embedding = if let Some(ref client) = ollama_client {
                client.embed(&first_prompt).await.ok()
            } else {
                None
            };

            graph::add_session(&graph_conn, &session, embedding.as_deref()).await?;

            if let Some(mtime) = current_mtime {
                dir_state.sessions.insert(session_id, mtime);
            }
            indexed += 1;
        }
    }

    save_state(&state)?;

    println!(
        "Indexed {indexed} sessions ({skipped} unchanged, {} dirs scanned)",
        entries.len()
    );
    Ok(())
}

pub async fn list_sessions(namespaces: &[String], limit: usize) -> Result<()> {
    let graph_conn = graph::connect().await?;
    let sessions = graph::get_sessions(&graph_conn, namespaces, limit).await?;

    if sessions.is_empty() {
        println!("No sessions indexed.");
        println!("\nRun 'c0 sessions index' to index sessions.");
        return Ok(());
    }

    println!(
        "{:<38} {:<12} {:<16} {}",
        "SESSION ID", "NAMESPACE", "CREATED", "FIRST PROMPT"
    );
    println!("{}", "-".repeat(100));

    for s in &sessions {
        let date = if s.created_at.len() >= 10 {
            &s.created_at[..10]
        } else {
            &s.created_at
        };
        let prompt = if s.first_prompt.len() > 40 {
            format!("{}...", safe_truncate(&s.first_prompt, 40))
        } else {
            s.first_prompt.clone()
        };
        let display_name = s
            .summary
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&prompt);
        let truncated = if display_name.len() > 50 {
            format!("{}...", safe_truncate(display_name, 50))
        } else {
            display_name.to_string()
        };

        println!(
            "{:<38} {:<12} {:<16} {}",
            s.session_id, s.namespace, date, truncated
        );
    }

    println!("\n{} sessions shown", sessions.len());
    Ok(())
}

pub async fn search_sessions(query: &str, namespaces: &[String], limit: usize) -> Result<()> {
    let semantic_config = config::SemanticConfig::load();
    let ollama_client = embeddings::OllamaClient::from_config(&semantic_config);

    let embedding = if let Some(ref client) = ollama_client {
        client.embed(query).await.ok()
    } else {
        None
    };

    let graph_conn = graph::connect().await?;
    let results =
        graph::search_sessions_hybrid(&graph_conn, query, embedding.as_deref(), limit, namespaces)
            .await?;

    if results.is_empty() {
        println!("No sessions found matching: \"{query}\"");
        return Ok(());
    }

    println!("Sessions matching: \"{query}\"\n");
    println!(
        "{:<6} {:<38} {:<12} {}",
        "SCORE", "SESSION ID", "NAMESPACE", "SUMMARY"
    );
    println!("{}", "-".repeat(100));

    for (s, score) in &results {
        let display = s
            .summary
            .as_deref()
            .filter(|v| !v.is_empty())
            .unwrap_or(&s.first_prompt);
        let truncated = if display.len() > 50 {
            format!("{}...", safe_truncate(display, 50))
        } else {
            display.to_string()
        };

        println!(
            "{:<6.2} {:<38} {:<12} {}",
            score, s.session_id, s.namespace, truncated
        );
    }

    println!("\n{} results", results.len());
    Ok(())
}

pub async fn resume_session(query: &str, namespaces: &[String]) -> Result<()> {
    let semantic_config = config::SemanticConfig::load();
    let ollama_client = embeddings::OllamaClient::from_config(&semantic_config);

    let embedding = if let Some(ref client) = ollama_client {
        client.embed(query).await.ok()
    } else {
        None
    };

    let graph_conn = graph::connect().await?;
    let results =
        graph::search_sessions_hybrid(&graph_conn, query, embedding.as_deref(), 1, namespaces)
            .await?;

    if let Some((session, score)) = results.first() {
        let display = session
            .summary
            .as_deref()
            .filter(|v| !v.is_empty())
            .unwrap_or(&session.first_prompt);
        let truncated = if display.len() > 80 {
            format!("{}...", safe_truncate(display, 80))
        } else {
            display.to_string()
        };

        println!("Best match ({score:.2}): {truncated}");
        if let Some(ref branch) = session.git_branch {
            println!("Branch: {branch}");
        }
        println!("\nclaude --resume {}", session.session_id);
    } else {
        println!("No sessions found matching: \"{query}\"");
    }

    Ok(())
}

const TURN_EMBED_MIN_CHARS: usize = 50;
const REFLECTION_EMBED_MIN_CHARS: usize = 50;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, Default)]
struct TurnsState {
    dirs: HashMap<String, TurnsDirState>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, Default)]
struct TurnsDirState {
    sessions: HashMap<String, u64>,
}

fn get_turns_state_path() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".c0/turns-state.json")
}

fn load_turns_state() -> TurnsState {
    let path = get_turns_state_path();
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|c| serde_json::from_str(&c).ok())
        .unwrap_or_default()
}

fn save_turns_state(state: &TurnsState) -> Result<()> {
    let path = get_turns_state_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let content = serde_json::to_string_pretty(state)?;
    // Atomic write: serialize to a sibling temp file then rename over the
    // target. This makes incremental per-session persistence crash-safe — a
    // process killed mid-write can never leave a truncated/corrupt
    // turns-state.json (which every import adapter reads on startup).
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, content)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

#[derive(Debug, Clone, Default)]
pub struct ExtractStats {
    pub sessions_extracted: u32,
    pub sessions_skipped: u32,
    pub turns_emitted: u32,
    pub reflections_emitted: u32,
    pub toolcalls_emitted: u32,
    pub embed_calls: u32,
    pub errors: u32,
}

#[derive(Debug, Clone, Default)]
struct ParsedSession {
    session_id: String,
    namespace: String,
    /// The Hermes `profile` this session ran under (e.g. "rosie"), when the
    /// source document carries one. Drives the source namespace so each
    /// profile's work lands in its own namespace on the shared graph.
    profile: Option<String>,
    cwd: String,
    git_branch: Option<String>,
    is_sidechain_overall: bool,
    first_prompt: String,
    summary: Option<String>,
    slug: Option<String>,
    created_at: String,
    ended_at: Option<String>,
    turns: Vec<ParsedTurn>,
    backfills: Vec<ToolResultBackfill>,
}

#[derive(Debug, Clone, Default)]
struct ParsedTurn {
    turn_id: String,
    role: String,
    text: String,
    model: Option<String>,
    timestamp: String,
    parent_turn_id: Option<String>,
    is_sidechain: bool,
    git_branch: Option<String>,
    cwd: Option<String>,
    input_tokens: Option<i64>,
    output_tokens: Option<i64>,
    cache_creation_tokens: Option<i64>,
    cache_read_tokens: Option<i64>,
    tool_use_count: i64,
    tool_use_names: Vec<String>,
    text_chars: i64,
    thinking_chars: i64,
    reflections: Vec<ParsedReflection>,
    toolcalls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone)]
struct ParsedReflection {
    reflection_id: String,
    text: String,
    signature: Option<String>,
}

#[derive(Debug, Clone)]
struct ParsedToolCall {
    tool_call_id: String,
    name: String,
    input_json: String,
    file_touches: Vec<FileTouch>,
    bash: Option<BashCall>,
}

fn ext_string(v: &serde_json::Value, key: &str) -> Option<String> {
    v.get(key)
        .and_then(|x| x.as_str())
        .map(std::string::ToString::to_string)
        .filter(|s| !s.is_empty())
}

fn ext_bool(v: &serde_json::Value, key: &str) -> Option<bool> {
    v.get(key).and_then(serde_json::Value::as_bool)
}

fn ext_i64(v: &serde_json::Value, key: &str) -> Option<i64> {
    v.get(key).and_then(serde_json::Value::as_i64)
}

fn touches_for_tool(name: &str, input: &serde_json::Value) -> Vec<FileTouch> {
    let action = match name {
        "Read" => "read",
        "Edit" | "MultiEdit" | "NotebookEdit" => "edit",
        "Write" => "write",
        "Grep" => "grep",
        "Glob" => "glob",
        _ => return Vec::new(),
    };

    let mut paths = Vec::new();
    if let Some(p) = input.get("file_path").and_then(|v| v.as_str())
        && !p.is_empty()
    {
        paths.push(p.to_string());
    }
    if let Some(p) = input.get("path").and_then(|v| v.as_str())
        && !p.is_empty()
        && !paths.iter().any(|q| q == p)
    {
        paths.push(p.to_string());
    }
    if let Some(p) = input.get("notebook_path").and_then(|v| v.as_str())
        && !p.is_empty()
    {
        paths.push(p.to_string());
    }

    paths
        .into_iter()
        .map(|p| FileTouch {
            path: p,
            action: action.to_string(),
        })
        .collect()
}

fn bash_call_for_tool(name: &str, input: &serde_json::Value) -> Option<BashCall> {
    if name != "Bash" {
        return None;
    }
    let cmd = input
        .get("command")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if cmd.is_empty() {
        return None;
    }
    let description = input
        .get("description")
        .and_then(|v| v.as_str())
        .map(std::string::ToString::to_string)
        .filter(|s| !s.is_empty());
    Some(BashCall { cmd, description })
}

fn extract_tool_result_text(content: &serde_json::Value) -> String {
    if let Some(s) = content.as_str() {
        return s.to_string();
    }
    if let Some(arr) = content.as_array() {
        let mut out = String::new();
        for block in arr {
            if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(t);
            }
        }
        return out;
    }
    String::new()
}

fn parse_jsonl_file(
    path: &PathBuf,
    namespace: &str,
    skip_sidechains: bool,
) -> Result<ParsedSession> {
    use std::io::BufRead;

    let file = std::fs::File::open(path)?;
    let reader = std::io::BufReader::new(file);

    let session_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();

    let mut parsed = ParsedSession {
        session_id: session_id.clone(),
        namespace: namespace.to_string(),
        ..ParsedSession::default()
    };

    let created_at = std::fs::metadata(path)
        .ok()
        .and_then(|m| m.created().ok())
        .map(|t| {
            let dt: chrono::DateTime<chrono::Utc> = t.into();
            dt.to_rfc3339()
        })
        .unwrap_or_default();
    parsed.created_at = created_at;

    let mut last_timestamp: Option<String> = None;
    let mut first_user_prompt_set = false;

    for line in reader.lines() {
        let Ok(line) = line else { continue };
        if line.is_empty() {
            continue;
        }
        let Ok(obj) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };

        let line_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");

        if parsed.cwd.is_empty()
            && let Some(c) = ext_string(&obj, "cwd")
        {
            parsed.cwd = c;
        }
        if parsed.git_branch.is_none() {
            parsed.git_branch = ext_string(&obj, "gitBranch");
        }

        if let Some(ts) = ext_string(&obj, "timestamp") {
            last_timestamp = Some(ts);
        }

        if line_type == "ai-title" {
            if let Some(t) = ext_string(&obj, "title") {
                parsed.slug = Some(t);
            }
            continue;
        }
        if line_type == "summary" {
            if let Some(s) = ext_string(&obj, "summary") {
                parsed.summary = Some(s);
            }
            continue;
        }

        if line_type != "user" && line_type != "assistant" {
            continue;
        }

        let is_sidechain = ext_bool(&obj, "isSidechain").unwrap_or(false);
        if is_sidechain {
            parsed.is_sidechain_overall = true;
            if skip_sidechains {
                continue;
            }
        }

        let Some(turn_id) = ext_string(&obj, "uuid") else {
            continue;
        };

        let parent_turn_id = ext_string(&obj, "parentUuid");
        let timestamp = ext_string(&obj, "timestamp").unwrap_or_default();
        let cwd = ext_string(&obj, "cwd");
        let git_branch = ext_string(&obj, "gitBranch");

        let msg = obj.get("message");
        let role = msg
            .and_then(|m| m.get("role"))
            .and_then(|r| r.as_str())
            .unwrap_or(line_type)
            .to_string();
        let model = msg.and_then(|m| ext_string(m, "model"));

        let usage = msg.and_then(|m| m.get("usage"));
        let input_tokens = usage.and_then(|u| ext_i64(u, "input_tokens"));
        let output_tokens = usage.and_then(|u| ext_i64(u, "output_tokens"));
        let cache_creation_tokens = usage.and_then(|u| ext_i64(u, "cache_creation_input_tokens"));
        let cache_read_tokens = usage.and_then(|u| ext_i64(u, "cache_read_input_tokens"));

        let mut turn = ParsedTurn {
            turn_id: turn_id.clone(),
            role,
            timestamp,
            parent_turn_id,
            is_sidechain,
            git_branch,
            cwd,
            model,
            input_tokens,
            output_tokens,
            cache_creation_tokens,
            cache_read_tokens,
            ..ParsedTurn::default()
        };

        let content = msg.and_then(|m| m.get("content"));

        if let Some(c) = content.and_then(|c| c.as_str()) {
            turn.text = c.to_string();
            turn.text_chars = c.len() as i64;
        } else if let Some(blocks) = content.and_then(|c| c.as_array()) {
            let mut text_buf = String::new();
            let mut reflection_idx = 0u32;
            let mut tool_names_seen: Vec<String> = Vec::new();

            for block in blocks {
                let block_type = block.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match block_type {
                    "text" => {
                        if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                            if !text_buf.is_empty() {
                                text_buf.push('\n');
                            }
                            text_buf.push_str(t);
                        }
                    }
                    "thinking" => {
                        if let Some(t) = block.get("thinking").and_then(|v| v.as_str()) {
                            if t.is_empty() {
                                continue;
                            }
                            let signature = ext_string(block, "signature");
                            turn.thinking_chars += t.len() as i64;
                            turn.reflections.push(ParsedReflection {
                                reflection_id: format!("{turn_id}#r{reflection_idx}"),
                                text: t.to_string(),
                                signature,
                            });
                            reflection_idx += 1;
                        }
                    }
                    "tool_use" => {
                        let id = ext_string(block, "id").unwrap_or_default();
                        if id.is_empty() {
                            continue;
                        }
                        let name = ext_string(block, "name").unwrap_or_default();
                        let input = block
                            .get("input")
                            .cloned()
                            .unwrap_or(serde_json::Value::Null);
                        let input_json = serde_json::to_string(&input).unwrap_or_default();
                        let file_touches = touches_for_tool(&name, &input);
                        let bash = bash_call_for_tool(&name, &input);

                        turn.tool_use_count += 1;
                        if !tool_names_seen.iter().any(|n| n == &name) {
                            tool_names_seen.push(name.clone());
                        }

                        turn.toolcalls.push(ParsedToolCall {
                            tool_call_id: id,
                            name,
                            input_json,
                            file_touches,
                            bash,
                        });
                    }
                    "tool_result" => {
                        let id = ext_string(block, "tool_use_id").unwrap_or_default();
                        if id.is_empty() {
                            continue;
                        }
                        let is_error = ext_bool(block, "is_error").unwrap_or(false);
                        let error_text = if is_error {
                            let raw = block
                                .get("content")
                                .map(extract_tool_result_text)
                                .unwrap_or_default();
                            if raw.is_empty() { None } else { Some(raw) }
                        } else {
                            None
                        };
                        parsed.backfills.push(ToolResultBackfill {
                            tool_call_id: id,
                            is_error,
                            error_text,
                        });
                    }
                    _ => {}
                }
            }

            turn.text_chars = text_buf.len() as i64;
            turn.text = text_buf;
            turn.tool_use_names = tool_names_seen;
        }

        if !first_user_prompt_set && turn.role == "user" && !turn.text.is_empty() {
            let snippet = if turn.text.len() > 4096 {
                safe_truncate(&turn.text, 4096)
            } else {
                &turn.text
            };
            parsed.first_prompt = snippet.to_string();
            first_user_prompt_set = true;
        }

        parsed.turns.push(turn);
    }

    parsed.ended_at = last_timestamp;

    if parsed.first_prompt.is_empty() {
        parsed.first_prompt = "No prompt".to_string();
    }

    Ok(parsed)
}

// ---------------------------------------------------------------------------
// Hermes agent session adapter
//
// Hermes (the harness behind Foreman/Fig/Rosie/Griot) persists each session as
// a single JSON document under `~/.hermes/webui/sessions/<id>.json` with a rich
// `messages` array plus a sibling `tool_calls` array. This adapter maps that
// shape into c0's internal `ParsedSession`/`ParsedTurn` model so the existing
// extract/enrich pipeline can ingest it unchanged. Claude Code ingestion is
// untouched — this is a second, opt-in source (`c0 sessions import --from hermes`).
// ---------------------------------------------------------------------------

/// Default directory holding Hermes webui session stores.
fn get_hermes_sessions_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".hermes/webui/sessions")
}

/// Convert a Hermes timestamp (epoch seconds as float, or RFC3339 string) into
/// an RFC3339 string, matching the timestamp shape c0's Turn model expects.
fn hermes_timestamp(v: Option<&serde_json::Value>) -> String {
    let Some(v) = v else {
        return String::new();
    };
    if let Some(s) = v.as_str() {
        return s.to_string();
    }
    if let Some(secs) = v.as_f64() {
        let nanos = ((secs.fract()) * 1_000_000_000.0).round() as u32;
        if let Some(dt) =
            chrono::DateTime::<chrono::Utc>::from_timestamp(secs.trunc() as i64, nanos)
        {
            return dt.to_rfc3339();
        }
    }
    String::new()
}

/// Pull the plain-text body out of a Hermes message `content` field, which is
/// usually a string but may be an array of `{type:"text",text}` blocks.
fn hermes_content_text(content: Option<&serde_json::Value>) -> String {
    match content {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(blocks)) => {
            let mut out = String::new();
            for block in blocks {
                if block.get("type").and_then(|t| t.as_str()) == Some("text")
                    && let Some(t) = block.get("text").and_then(|t| t.as_str())
                {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

/// Build a `ParsedToolCall` from one entry of a Hermes assistant message's
/// `tool_calls` array (OpenAI-style `{id, function:{name, arguments}}`).
fn hermes_tool_call(tc: &serde_json::Value) -> Option<ParsedToolCall> {
    let id = ext_string(tc, "id")
        .or_else(|| ext_string(tc, "call_id"))
        .unwrap_or_default();
    if id.is_empty() {
        return None;
    }
    let func = tc.get("function");
    let name = func
        .and_then(|f| ext_string(f, "name"))
        .or_else(|| ext_string(tc, "name"))
        .unwrap_or_default();

    // `arguments` is a JSON string in the OpenAI convention; parse it so file
    // touches / bash detection see structured input, and store canonical JSON.
    let args_raw = func
        .and_then(|f| f.get("arguments"))
        .or_else(|| tc.get("arguments"));
    let input: serde_json::Value = match args_raw {
        Some(serde_json::Value::String(s)) => {
            serde_json::from_str(s).unwrap_or(serde_json::Value::Null)
        }
        Some(other) => other.clone(),
        None => serde_json::Value::Null,
    };
    let input_json = serde_json::to_string(&input).unwrap_or_default();
    let file_touches = touches_for_hermes_tool(&name, &input);
    let bash = bash_call_for_hermes_tool(&name, &input);

    Some(ParsedToolCall {
        tool_call_id: id,
        name,
        input_json,
        file_touches,
        bash,
    })
}

/// Map a Hermes tool name + input to file touches. Hermes tool names differ
/// from Claude Code's (`read_file`/`write_file`/`patch`/`search_files`), so we
/// translate before delegating to the shared Claude-Code path.
fn touches_for_hermes_tool(name: &str, input: &serde_json::Value) -> Vec<FileTouch> {
    let action = match name {
        "read_file" => "read",
        "write_file" => "write",
        "patch" => "edit",
        "search_files" => "grep",
        _ => return Vec::new(),
    };
    if let Some(p) = input.get("path").and_then(|v| v.as_str())
        && !p.is_empty()
    {
        return vec![FileTouch {
            path: p.to_string(),
            action: action.to_string(),
        }];
    }
    Vec::new()
}

/// Map a Hermes `terminal` tool call to a `BashCall`.
fn bash_call_for_hermes_tool(name: &str, input: &serde_json::Value) -> Option<BashCall> {
    if name != "terminal" {
        return None;
    }
    let cmd = input
        .get("command")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if cmd.is_empty() {
        return None;
    }
    Some(BashCall {
        cmd,
        description: None,
    })
}

/// The graph identity for a Hermes session: the file stem, exactly like the
/// sibling Claude Code path. Used for both the incremental dedupe/skip state
/// key and the Session/Turn MERGE key.
fn hermes_file_session_id(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string()
}

struct HermesFileDecision {
    session_id: String,
    current_mtime: Option<u64>,
    skip: bool,
}

/// Resolve a Hermes session file's identity and whether it can be skipped,
/// using only its path and `stat()` — no read/parse. The returned
/// `session_id` is the same key `import_hermes_sessions` stores the mtime
/// under after processing, so the skip-check lookup and the post-write
/// store always agree.
fn hermes_dedupe_decision(
    dir_state: &TurnsDirState,
    path: &PathBuf,
    force: bool,
) -> Option<HermesFileDecision> {
    let session_id = hermes_file_session_id(path);
    if session_id.is_empty() {
        return None;
    }
    let current_mtime = file_mtime_ms(path);
    let stored_mtime = dir_state.sessions.get(&session_id).copied();
    let skip = !force && stored_mtime == current_mtime && current_mtime.is_some();
    Some(HermesFileDecision {
        session_id,
        current_mtime,
        skip,
    })
}

/// Parse a Hermes webui session `.json` document into c0's `ParsedSession`.
/// Production code reads+parses once and calls `parse_hermes_session_doc`
/// directly (see `import_hermes_sessions`); this path-based wrapper only
/// remains for tests that don't already have a parsed document in hand.
#[cfg(test)]
fn parse_hermes_session(path: &Path) -> Result<ParsedSession> {
    let content = std::fs::read_to_string(path)?;
    let doc: serde_json::Value = serde_json::from_str(&content)?;
    Ok(parse_hermes_session_doc(&doc, path))
}

/// Same as `parse_hermes_session`, but for a document already read and
/// parsed by the caller (avoids a redundant read+parse of the same file).
fn parse_hermes_session_doc(doc: &serde_json::Value, path: &Path) -> ParsedSession {
    let session_id = hermes_file_session_id(path);

    let workspace = ext_string(doc, "workspace")
        .or_else(|| ext_string(doc, "created_workspace"))
        .unwrap_or_default();
    // Prefer the Hermes `profile` as the source namespace so each profile's
    // work lands in its own bucket on the shared graph. Fall back to the
    // workspace-derived namespace when no profile is present.
    let profile = ext_string(doc, "profile")
        .and_then(|p| crate::claude::sanitize_topic_label(Some(&p)));
    let namespace = if let Some(ref p) = profile {
        p.clone()
    } else if workspace.is_empty() {
        "global".to_string()
    } else {
        namespace_for_path(Path::new(&workspace))
    };

    let created_at = hermes_timestamp(doc.get("created_at"));
    let ended_at = {
        let t = hermes_timestamp(doc.get("updated_at"));
        if t.is_empty() { None } else { Some(t) }
    };

    let doc_model = ext_string(doc, "model");

    let mut parsed = ParsedSession {
        session_id: session_id.clone(),
        namespace,
        profile,
        cwd: workspace.clone(),
        git_branch: ext_string(doc, "worktree_branch"),
        is_sidechain_overall: false,
        summary: ext_string(doc, "title"),
        slug: ext_string(doc, "title"),
        created_at,
        ended_at,
        ..ParsedSession::default()
    };

    let empty = Vec::new();
    let messages = doc
        .get("messages")
        .and_then(|m| m.as_array())
        .unwrap_or(&empty);

    let mut first_user_prompt_set = false;

    for (idx, msg) in messages.iter().enumerate() {
        let role = ext_string(msg, "role").unwrap_or_default();
        if role.is_empty() {
            continue;
        }

        let text = hermes_content_text(msg.get("content"));
        let timestamp = hermes_timestamp(msg.get("timestamp"));
        // Hermes messages carry no stable per-message id; synthesise a
        // deterministic one so reply chains and re-imports stay stable.
        let turn_id = format!("{session_id}#m{idx}");
        let parent_turn_id = if idx == 0 {
            None
        } else {
            Some(format!("{session_id}#m{}", idx - 1))
        };

        let mut turn = ParsedTurn {
            turn_id: turn_id.clone(),
            role: role.clone(),
            text: text.clone(),
            model: if role == "assistant" {
                doc_model.clone()
            } else {
                None
            },
            timestamp,
            parent_turn_id,
            is_sidechain: false,
            git_branch: parsed.git_branch.clone(),
            cwd: if workspace.is_empty() {
                None
            } else {
                Some(workspace.clone())
            },
            text_chars: text.len() as i64,
            ..ParsedTurn::default()
        };

        // Reasoning → reflection. Hermes stores it as `reasoning_content`
        // (preferred) or `reasoning`, both plain strings.
        let reasoning =
            ext_string(msg, "reasoning_content").or_else(|| ext_string(msg, "reasoning"));
        if let Some(r) = reasoning {
            turn.thinking_chars += r.len() as i64;
            turn.reflections.push(ParsedReflection {
                reflection_id: format!("{turn_id}#r0"),
                text: r,
                signature: None,
            });
        }

        // Assistant tool calls live in a per-message `tool_calls` array.
        if let Some(tcs) = msg.get("tool_calls").and_then(|t| t.as_array()) {
            for tc in tcs {
                if let Some(parsed_tc) = hermes_tool_call(tc) {
                    turn.tool_use_count += 1;
                    if !turn.tool_use_names.iter().any(|n| n == &parsed_tc.name) {
                        turn.tool_use_names.push(parsed_tc.name.clone());
                    }
                    turn.toolcalls.push(parsed_tc);
                }
            }
        }

        if !first_user_prompt_set && role == "user" && !turn.text.is_empty() {
            let snippet = if turn.text.len() > 4096 {
                safe_truncate(&turn.text, 4096)
            } else {
                &turn.text
            };
            parsed.first_prompt = snippet.to_string();
            first_user_prompt_set = true;
        }

        parsed.turns.push(turn);
    }

    if parsed.first_prompt.is_empty() {
        parsed.first_prompt = "No prompt".to_string();
    }

    parsed
}

async fn embed_text_opt(
    client: Option<&embeddings::OllamaClient>,
    text: &str,
    min_chars: usize,
) -> (Option<Vec<f32>>, u32) {
    if text.len() < min_chars {
        return (None, 0);
    }
    let Some(c) = client else {
        return (None, 0);
    };
    match c.embed(text).await {
        Ok(emb) => (Some(emb), 1),
        Err(_) => (None, 0),
    }
}

async fn write_parsed_session(
    graph_conn: &neo4rs::Graph,
    parsed: ParsedSession,
    ollama: Option<&embeddings::OllamaClient>,
    stats: &mut ExtractStats,
) -> Result<()> {
    let session = Session {
        session_id: parsed.session_id.clone(),
        slug: parsed.slug.clone(),
        cwd: parsed.cwd.clone(),
        namespace: parsed.namespace.clone(),
        first_prompt: parsed.first_prompt.clone(),
        summary: parsed.summary.clone(),
        git_branch: parsed.git_branch.clone(),
        created_at: parsed.created_at.clone(),
        ended_at: parsed.ended_at.clone(),
        message_count: Some(parsed.turns.len() as i64),
        is_sidechain: parsed.is_sidechain_overall,
    };

    let session_embed_text = format!(
        "{} {}",
        parsed.first_prompt,
        parsed.summary.as_deref().unwrap_or("")
    );
    let (session_emb, n) = embed_text_opt(ollama, &session_embed_text, TURN_EMBED_MIN_CHARS).await;
    stats.embed_calls += n;
    graph::add_session(graph_conn, &session, session_emb.as_deref()).await?;

    graph::delete_session_turns(graph_conn, &parsed.session_id).await?;

    let mut agg = SessionAggregates::default();

    for pturn in &parsed.turns {
        let (turn_emb, n) = embed_text_opt(ollama, &pturn.text, TURN_EMBED_MIN_CHARS).await;
        stats.embed_calls += n;

        let turn = Turn {
            turn_id: pturn.turn_id.clone(),
            session_id: parsed.session_id.clone(),
            namespace: parsed.namespace.clone(),
            role: pturn.role.clone(),
            text: pturn.text.clone(),
            model: pturn.model.clone(),
            timestamp: pturn.timestamp.clone(),
            parent_turn_id: pturn.parent_turn_id.clone(),
            is_sidechain: pturn.is_sidechain,
            git_branch: pturn.git_branch.clone(),
            cwd: pturn.cwd.clone(),
            input_tokens: pturn.input_tokens,
            output_tokens: pturn.output_tokens,
            cache_creation_tokens: pturn.cache_creation_tokens,
            cache_read_tokens: pturn.cache_read_tokens,
            tool_use_count: pturn.tool_use_count,
            tool_use_names: pturn.tool_use_names.clone(),
        };
        graph::add_turn(graph_conn, &turn, turn_emb.as_deref()).await?;
        stats.turns_emitted += 1;

        agg.total_turns += 1;
        agg.total_text_chars += pturn.text_chars;
        agg.total_thinking_chars += pturn.thinking_chars;
        agg.total_input_tokens += pturn.input_tokens.unwrap_or(0);
        agg.total_output_tokens += pturn.output_tokens.unwrap_or(0);
        agg.total_tool_calls += pturn.tool_use_count;

        for refl in &pturn.reflections {
            let (refl_emb, n) =
                embed_text_opt(ollama, &refl.text, REFLECTION_EMBED_MIN_CHARS).await;
            stats.embed_calls += n;
            let r = Reflection {
                reflection_id: refl.reflection_id.clone(),
                turn_id: pturn.turn_id.clone(),
                session_id: parsed.session_id.clone(),
                namespace: parsed.namespace.clone(),
                text: refl.text.clone(),
                signature: refl.signature.clone(),
                timestamp: pturn.timestamp.clone(),
            };
            graph::add_reflection(graph_conn, &r, refl_emb.as_deref()).await?;
            stats.reflections_emitted += 1;
        }

        for tc in &pturn.toolcalls {
            let record = ToolCallRecord {
                tool_call_id: tc.tool_call_id.clone(),
                turn_id: pturn.turn_id.clone(),
                session_id: parsed.session_id.clone(),
                namespace: parsed.namespace.clone(),
                name: tc.name.clone(),
                input_json: tc.input_json.clone(),
                timestamp: pturn.timestamp.clone(),
            };
            graph::add_toolcall(graph_conn, &record, &tc.file_touches, tc.bash.as_ref()).await?;
            stats.toolcalls_emitted += 1;
        }
    }

    for bf in &parsed.backfills {
        graph::backfill_toolcall_result(graph_conn, bf).await?;
    }

    graph::build_reply_chain(graph_conn, &parsed.session_id).await?;
    graph::update_session_aggregates(graph_conn, &parsed.session_id, &agg).await?;

    Ok(())
}

fn find_jsonl_for_session(session_id: &str) -> Option<(PathBuf, String)> {
    let projects_dir = get_projects_dir();
    let entries = std::fs::read_dir(&projects_dir).ok()?;
    for entry in entries.flatten() {
        if !entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
            continue;
        }
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let candidate = entry.path().join(format!("{session_id}.jsonl"));
        if candidate.exists() {
            return Some((candidate, dir_name));
        }
    }
    None
}

pub async fn extract_session(
    session_id: &str,
    force: bool,
    skip_sidechains: bool,
) -> Result<ExtractStats> {
    let Some((path, dir_name)) = find_jsonl_for_session(session_id) else {
        anyhow::bail!("No JSONL file found for session {session_id} under ~/.claude/projects/");
    };

    let namespace = derive_namespace(&dir_name);
    let semantic_config = config::SemanticConfig::load();
    let ollama = embeddings::OllamaClient::from_config(&semantic_config);
    let graph_conn = graph::connect().await?;
    graph::ensure_turn_indexes(&graph_conn).await?;

    let mut state = load_turns_state();
    let dir_state = state.dirs.entry(dir_name.clone()).or_default();

    let current_mtime = file_mtime_ms(&path);
    let stored_mtime = dir_state.sessions.get(session_id).copied();

    let mut stats = ExtractStats::default();

    if !force && stored_mtime == current_mtime && current_mtime.is_some() {
        stats.sessions_skipped += 1;
        println!("Skipped {session_id} (unchanged since last extract). Use --force to rebuild.");
        return Ok(stats);
    }

    println!("Extracting session {session_id} (namespace: {namespace})");
    let parsed = parse_jsonl_file(&path, &namespace, skip_sidechains)?;
    println!(
        "  parsed {} turn(s), {} reflection(s), {} toolcall(s)",
        parsed.turns.len(),
        parsed
            .turns
            .iter()
            .map(|t| t.reflections.len())
            .sum::<usize>(),
        parsed
            .turns
            .iter()
            .map(|t| t.toolcalls.len())
            .sum::<usize>(),
    );

    write_parsed_session(&graph_conn, parsed, ollama.as_ref(), &mut stats).await?;
    stats.sessions_extracted += 1;

    if let Some(m) = current_mtime {
        dir_state.sessions.insert(session_id.to_string(), m);
    }
    save_turns_state(&state)?;

    println!(
        "  ✓ {} turns, {} reflections, {} toolcalls, {} embeds",
        stats.turns_emitted, stats.reflections_emitted, stats.toolcalls_emitted, stats.embed_calls
    );
    Ok(stats)
}

pub async fn extract_all(force: bool, skip_sidechains: bool) -> Result<ExtractStats> {
    let projects_dir = get_projects_dir();
    if !projects_dir.exists() {
        println!("No Claude projects directory found.");
        return Ok(ExtractStats::default());
    }

    let semantic_config = config::SemanticConfig::load();
    let ollama = embeddings::OllamaClient::from_config(&semantic_config);
    let graph_conn = graph::connect().await?;
    graph::ensure_turn_indexes(&graph_conn).await?;

    let mut state = load_turns_state();
    let mut stats = ExtractStats::default();

    let dirs: Vec<_> = std::fs::read_dir(&projects_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|ft| ft.is_dir()).unwrap_or(false))
        .collect();

    let total_dirs = dirs.len();
    println!("Scanning {total_dirs} project directories under ~/.claude/projects/");

    use std::io::Write;
    for entry in &dirs {
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let namespace = derive_namespace(&dir_name);
        let dir_state = state.dirs.entry(dir_name.clone()).or_default();

        let jsonl_files: Vec<_> = match std::fs::read_dir(entry.path()) {
            Ok(rd) => rd
                .filter_map(std::result::Result::ok)
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("jsonl"))
                .collect(),
            Err(_) => continue,
        };

        for f in &jsonl_files {
            let path = f.path();
            let session_id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            if session_id.is_empty() {
                continue;
            }

            let current_mtime = file_mtime_ms(&path);
            let stored_mtime = dir_state.sessions.get(&session_id).copied();

            if !force && stored_mtime == current_mtime && current_mtime.is_some() {
                stats.sessions_skipped += 1;
                continue;
            }

            match parse_jsonl_file(&path, &namespace, skip_sidechains) {
                Ok(parsed) => {
                    let n_turns = parsed.turns.len();
                    let n_refl: usize = parsed.turns.iter().map(|t| t.reflections.len()).sum();
                    let n_tc: usize = parsed.turns.iter().map(|t| t.toolcalls.len()).sum();
                    print!(
                        "  [{namespace}] {session_id} → {n_turns} turn(s), {n_refl} refl, {n_tc} tc ... "
                    );
                    std::io::stdout().flush().ok();

                    match write_parsed_session(&graph_conn, parsed, ollama.as_ref(), &mut stats)
                        .await
                    {
                        Ok(()) => {
                            stats.sessions_extracted += 1;
                            if let Some(m) = current_mtime {
                                dir_state.sessions.insert(session_id, m);
                            }
                            println!("✓");
                        }
                        Err(e) => {
                            stats.errors += 1;
                            println!("✗ {e}");
                        }
                    }
                }
                Err(e) => {
                    stats.errors += 1;
                    eprintln!("  parse error for {session_id}: {e}");
                }
            }
        }
    }

    save_turns_state(&state)?;

    println!();
    println!(
        "Extracted {} session(s) ({} skipped, {} errors)",
        stats.sessions_extracted, stats.sessions_skipped, stats.errors
    );
    println!(
        "Emitted {} turn(s), {} reflection(s), {} toolcall(s), {} embedding call(s)",
        stats.turns_emitted, stats.reflections_emitted, stats.toolcalls_emitted, stats.embed_calls
    );
    Ok(stats)
}

/// Import all Hermes agent sessions under `~/.hermes/webui/sessions/*.json`
/// into the graph, reusing the same turn/reflection/toolcall pipeline as the
/// Claude Code path. Incremental via the turns-state store, keyed under a
/// synthetic `hermes` dir name so it never collides with Claude project dirs.
pub async fn import_hermes_sessions(force: bool) -> Result<ExtractStats> {
    let sessions_dir = get_hermes_sessions_dir();
    if !sessions_dir.exists() {
        println!(
            "No Hermes sessions directory found at {}",
            sessions_dir.display()
        );
        return Ok(ExtractStats::default());
    }

    let semantic_config = config::SemanticConfig::load();
    let ollama = embeddings::OllamaClient::from_config(&semantic_config);
    let graph_conn = graph::connect().await?;
    graph::ensure_turn_indexes(&graph_conn).await?;

    let mut state = load_turns_state();
    let mut stats = ExtractStats::default();

    // Session stores are top-level `*.json` files; skip the `_index.json`
    // sidecar and the `_turn_journal` / `_run_journal` subdirectories.
    let json_files: Vec<_> = std::fs::read_dir(&sessions_dir)?
        .filter_map(std::result::Result::ok)
        .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("json"))
        .filter(|e| {
            e.file_name()
                .to_str()
                .map(|n| !n.starts_with('_'))
                .unwrap_or(false)
        })
        .collect();

    println!(
        "Scanning {} Hermes session store(s) under {}",
        json_files.len(),
        sessions_dir.display()
    );

    let dir_state = state.dirs.entry("hermes".to_string()).or_default();

    use std::io::Write;
    for f in &json_files {
        let path = f.path();
        let Some(decision) = hermes_dedupe_decision(dir_state, &path, force) else {
            continue;
        };
        if decision.skip {
            stats.sessions_skipped += 1;
            continue;
        }
        let session_id = decision.session_id;
        let current_mtime = decision.current_mtime;

        let content = match std::fs::read_to_string(&path) {
            Ok(c) => c,
            Err(e) => {
                stats.errors += 1;
                eprintln!("  read error for {}: {e}", path.display());
                continue;
            }
        };
        let doc: serde_json::Value = match serde_json::from_str(&content) {
            Ok(d) => d,
            Err(e) => {
                stats.errors += 1;
                eprintln!("  parse error for {}: {e}", path.display());
                continue;
            }
        };

        let parsed = parse_hermes_session_doc(&doc, &path);
        let namespace = parsed.namespace.clone();
        let n_turns = parsed.turns.len();
        let n_refl: usize = parsed.turns.iter().map(|t| t.reflections.len()).sum();
        let n_tc: usize = parsed.turns.iter().map(|t| t.toolcalls.len()).sum();
        print!("  [{namespace}] {session_id} → {n_turns} turn(s), {n_refl} refl, {n_tc} tc ... ");
        std::io::stdout().flush().ok();

        match write_parsed_session(&graph_conn, parsed, ollama.as_ref(), &mut stats).await {
            Ok(()) => {
                stats.sessions_extracted += 1;
                if let Some(m) = current_mtime {
                    dir_state.sessions.insert(session_id, m);
                }
                println!("✓");
            }
            Err(e) => {
                stats.errors += 1;
                println!("✗ {e}");
            }
        }
    }

    save_turns_state(&state)?;

    println!();
    println!(
        "Imported {} Hermes session(s) ({} skipped, {} errors)",
        stats.sessions_extracted, stats.sessions_skipped, stats.errors
    );
    println!(
        "Emitted {} turn(s), {} reflection(s), {} toolcall(s), {} embedding call(s)",
        stats.turns_emitted, stats.reflections_emitted, stats.toolcalls_emitted, stats.embed_calls
    );
    Ok(stats)
}

// ---------------------------------------------------------------------------
// Hermes `state.db` (SQLite) source adapter.
//
// Ingests Hermes agent session stores directly from their SQLite database
// (`state.db`) rather than the exported webui JSON. Reuses the shared parse
// helpers (`hermes_timestamp`, `hermes_content_text`, `hermes_tool_call`,
// `safe_truncate`) and the shared graph writer (`write_parsed_session`) so both
// adapters produce identical graph shapes. Read-only throughout: opened with
// `SQLITE_OPEN_READ_ONLY`, and only the base `messages`/`sessions` tables are
// touched (never the FTS shadow tables).
// ---------------------------------------------------------------------------
#[cfg(feature = "sessions")]
const HERMES_DB_MESSAGE_QUERY: &str = "SELECT id, role, content, tool_calls, tool_name, \
     reasoning, reasoning_content, timestamp, token_count \
     FROM messages \
     WHERE session_id = ?1 AND active = 1 AND \"_compressed_summary\" = 0 \
     AND role <> 'session_meta' \
     ORDER BY timestamp, id";

/// One row of the Hermes `sessions` table, limited to the columns the adapter
/// reads.
#[cfg(feature = "sessions")]
#[derive(Debug, Clone)]
struct HermesDbSessionRow {
    id: String,
    source: String,
    cwd: Option<String>,
    git_branch: Option<String>,
    started_at: f64,
    last_activity_at: Option<f64>,
    title: Option<String>,
    model: Option<String>,
    message_count: Option<i64>,
}

/// One row of the Hermes `messages` table, limited to the columns the adapter
/// reads.
#[cfg(feature = "sessions")]
#[derive(Debug, Clone)]
struct HermesDbMessageRow {
    id: i64,
    role: String,
    content: Option<String>,
    tool_calls: Option<String>,
    reasoning: Option<String>,
    reasoning_content: Option<String>,
    timestamp: f64,
    token_count: Option<i64>,
}

/// The filesystem root under which Hermes stores its SQLite session databases.
/// Honours the `[sessions] hermes_db_root` override, else `~/.hermes`.
#[cfg(feature = "sessions")]
fn get_hermes_db_root(settings: &config::SessionsSettings) -> PathBuf {
    settings.hermes_db_root.clone().unwrap_or_else(|| {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".hermes")
    })
}

/// Derive the ingest namespace for a Hermes `state.db` from its path alone:
/// `.../profiles/<name>/state.db` → `<name>`, a bare `<root>/state.db` →
/// `"default"`. The profile name is run through the same topic sanitizer the
/// JSON adapter uses so both harnesses resolve profile namespaces identically.
#[cfg(feature = "sessions")]
fn namespace_for_db_path(db_path: &Path) -> String {
    if let Some(profile_dir) = db_path.parent()
        && let Some(grandparent) = profile_dir.parent()
        && grandparent.file_name().and_then(|n| n.to_str()) == Some("profiles")
        && let Some(name) = profile_dir.file_name().and_then(|n| n.to_str())
    {
        return crate::claude::sanitize_topic_label(Some(name))
            .unwrap_or_else(|| name.to_string());
    }
    "default".to_string()
}

/// Discover every ingestable Hermes `state.db` under `root`: the default
/// profile's `root/state.db` (namespace `"default"`) plus each
/// `root/profiles/<name>/state.db` (namespace `<name>`), FILTERED to the
/// configured `allowed_profiles` allow-list. A profile absent from the
/// allow-list is never returned, so it can never be ingested.
#[cfg(feature = "sessions")]
fn discover_hermes_dbs(root: &Path, allowed_profiles: &[String]) -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();

    let default_db = root.join("state.db");
    if default_db.exists() && allowed_profiles.iter().any(|p| p == "default") {
        out.push((default_db, "default".to_string()));
    }

    let profiles_dir = root.join("profiles");
    if let Ok(entries) = std::fs::read_dir(&profiles_dir) {
        let mut profile_dbs: Vec<(PathBuf, String)> = entries
            .filter_map(std::result::Result::ok)
            .filter(|e| e.file_type().map(|ft| ft.is_dir()).unwrap_or(false))
            .filter_map(|e| {
                let name = e.file_name().to_str()?.to_string();
                let db = e.path().join("state.db");
                let ns = namespace_for_db_path(&db);
                // Allow-list may name either the raw profile dir or its
                // sanitized namespace; accept a match on either.
                if !allowed_profiles.iter().any(|p| p == &name || p == &ns) {
                    return None;
                }
                if db.exists() { Some((db, ns)) } else { None }
            })
            .collect();
        profile_dbs.sort_by(|a, b| a.1.cmp(&b.1));
        out.extend(profile_dbs);
    }

    out
}

/// Open a Hermes `state.db` strictly read-only. Never mutates the live store.
#[cfg(feature = "sessions")]
fn open_hermes_db_readonly(path: &Path) -> Result<rusqlite::Connection> {
    let conn = rusqlite::Connection::open_with_flags(
        path,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    Ok(conn)
}

/// Convert a Hermes epoch-seconds float into the RFC3339 string c0's Turn model
/// expects, via the shared `hermes_timestamp` helper.
#[cfg(feature = "sessions")]
fn hermes_db_timestamp(secs: f64) -> String {
    hermes_timestamp(Some(&serde_json::json!(secs)))
}

/// Pull the plain-text body out of a `messages.content` cell. Usually plain
/// text, but tolerate a JSON array of `{type:"text",text}` blocks by
/// delegating to the shared `hermes_content_text` helper.
#[cfg(feature = "sessions")]
fn hermes_db_content_text(content: Option<&str>) -> String {
    let Some(c) = content else {
        return String::new();
    };
    if let Ok(v @ serde_json::Value::Array(_)) = serde_json::from_str::<serde_json::Value>(c) {
        return hermes_content_text(Some(&v));
    }
    c.to_string()
}

/// Whether `table` has a column named `column`. Used to conditionally apply an
/// `archived = 0` filter only when the schema carries that column.
#[cfg(feature = "sessions")]
fn hermes_db_table_has_column(
    conn: &rusqlite::Connection,
    table: &str,
    column: &str,
) -> Result<bool> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let name: String = row.get(1)?;
        if name == column {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The current high-watermark for a session: `MAX(messages.id)` over ALL of its
/// rows. `messages.id` is a monotonic AUTOINCREMENT rowid, so any newly
/// appended message strictly increases this value — the basis for incremental
/// dedup.
#[cfg(feature = "sessions")]
fn hermes_db_max_message_id(
    conn: &rusqlite::Connection,
    session_id: &str,
) -> Result<Option<u64>> {
    let max: Option<i64> = conn.query_row(
        "SELECT MAX(id) FROM messages WHERE session_id = ?1",
        [session_id],
        |row| row.get(0),
    )?;
    Ok(max.map(|m| m.max(0) as u64))
}

/// Whether a session `source` is in the configured ingest allow-list.
#[cfg(feature = "sessions")]
fn hermes_db_source_allowed(source: &str, allowed: &[String]) -> bool {
    allowed.iter().any(|s| s == source)
}

/// Store-aware skip decision for one session: skip when we have already
/// ingested up to the current `MAX(id)` and the caller did not force. A `None`
/// current max (session with no messages) is never skipped on its own merits
/// but yields no turns anyway.
#[cfg(feature = "sessions")]
fn hermes_db_dedupe_skip(
    stored_max: Option<u64>,
    current_max: Option<u64>,
    force: bool,
) -> bool {
    !force && current_max.is_some() && stored_max == current_max
}

/// Read every ingestable row of the `sessions` table (skipping `archived` rows
/// when that column exists), limited to the columns the adapter needs.
#[cfg(feature = "sessions")]
fn read_hermes_db_sessions(conn: &rusqlite::Connection) -> Result<Vec<HermesDbSessionRow>> {
    let has_archived = hermes_db_table_has_column(conn, "sessions", "archived")?;
    let sql = if has_archived {
        "SELECT id, source, cwd, git_branch, started_at, last_activity_at, title, model, \
         message_count FROM sessions WHERE archived = 0"
    } else {
        "SELECT id, source, cwd, git_branch, started_at, last_activity_at, title, model, \
         message_count FROM sessions"
    };
    let mut stmt = conn.prepare(sql)?;
    let rows = stmt.query_map([], |row| {
        Ok(HermesDbSessionRow {
            id: row.get(0)?,
            source: row.get(1)?,
            cwd: row.get(2)?,
            git_branch: row.get(3)?,
            started_at: row.get(4)?,
            last_activity_at: row.get(5)?,
            title: row.get(6)?,
            model: row.get(7)?,
            message_count: row.get(8)?,
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

/// Build a `ParsedSession` from one `sessions` row plus its active,
/// non-summary, non-meta `messages`. Mirrors `parse_hermes_session_doc`, but
/// keyed off REAL `messages.id` values so `turn_id`s are stable across
/// re-imports and reply chains stay intact.
#[cfg(feature = "sessions")]
fn parse_hermes_db_session(
    conn: &rusqlite::Connection,
    session_row: &HermesDbSessionRow,
    namespace: &str,
) -> Result<ParsedSession> {
    let session_id = session_row.id.clone();
    let cwd = session_row.cwd.clone().unwrap_or_default();
    let git_branch = session_row.git_branch.clone().filter(|b| !b.is_empty());
    let created_at = hermes_db_timestamp(session_row.started_at);
    let ended_at = session_row
        .last_activity_at
        .map(hermes_db_timestamp)
        .filter(|s| !s.is_empty());
    let title = session_row.title.clone().filter(|t| !t.is_empty());

    let mut parsed = ParsedSession {
        session_id: session_id.clone(),
        namespace: namespace.to_string(),
        profile: None,
        cwd: cwd.clone(),
        git_branch: git_branch.clone(),
        is_sidechain_overall: false,
        summary: title.clone(),
        slug: title,
        created_at,
        ended_at,
        ..ParsedSession::default()
    };

    let mut stmt = conn.prepare(HERMES_DB_MESSAGE_QUERY)?;
    let rows = stmt.query_map([&session_id], |row| {
        Ok(HermesDbMessageRow {
            id: row.get(0)?,
            role: row.get(1)?,
            content: row.get(2)?,
            tool_calls: row.get(3)?,
            reasoning: row.get(5)?,
            reasoning_content: row.get(6)?,
            timestamp: row.get(7)?,
            token_count: row.get(8)?,
        })
    })?;

    let mut first_user_prompt_set = false;
    let mut prev_turn_id: Option<String> = None;
    for row in rows {
        let m = row?;
        let msg_id = m.id;
        let role = m.role;
        let turn_id = format!("{session_id}#m{msg_id}");
        let text = hermes_db_content_text(m.content.as_deref());
        let timestamp = hermes_db_timestamp(m.timestamp);

        let mut turn = ParsedTurn {
            turn_id: turn_id.clone(),
            role: role.clone(),
            text: text.clone(),
            model: if role == "assistant" {
                session_row.model.clone().filter(|s| !s.is_empty())
            } else {
                None
            },
            timestamp,
            parent_turn_id: prev_turn_id.clone(),
            is_sidechain: false,
            git_branch: git_branch.clone(),
            cwd: if cwd.is_empty() {
                None
            } else {
                Some(cwd.clone())
            },
            input_tokens: m.token_count,
            text_chars: text.len() as i64,
            ..ParsedTurn::default()
        };

        // Reasoning → reflection. Hermes stores it as `reasoning_content`
        // (preferred) or `reasoning`, both plain strings.
        let reasoning = m
            .reasoning_content
            .filter(|s| !s.is_empty())
            .or_else(|| m.reasoning.filter(|s| !s.is_empty()));
        if let Some(r) = reasoning {
            turn.thinking_chars += r.len() as i64;
            turn.reflections.push(ParsedReflection {
                reflection_id: format!("{turn_id}#r0"),
                text: r,
                signature: None,
            });
        }

        // Assistant tool calls live in the per-message `tool_calls` JSON blob
        // (OpenAI shape). Parse and translate each via the shared helper.
        if let Some(tc_json) = m.tool_calls.as_deref().filter(|s| !s.is_empty())
            && let Ok(serde_json::Value::Array(tcs)) =
                serde_json::from_str::<serde_json::Value>(tc_json)
        {
            for tc in &tcs {
                if let Some(parsed_tc) = hermes_tool_call(tc) {
                    turn.tool_use_count += 1;
                    if !turn.tool_use_names.iter().any(|n| n == &parsed_tc.name) {
                        turn.tool_use_names.push(parsed_tc.name.clone());
                    }
                    turn.toolcalls.push(parsed_tc);
                }
            }
        }

        if !first_user_prompt_set && role == "user" && !turn.text.is_empty() {
            let snippet = if turn.text.len() > 4096 {
                safe_truncate(&turn.text, 4096)
            } else {
                &turn.text
            };
            parsed.first_prompt = snippet.to_string();
            first_user_prompt_set = true;
        }

        prev_turn_id = Some(turn_id);
        parsed.turns.push(turn);
    }

    if parsed.first_prompt.is_empty() {
        parsed.first_prompt = "No prompt".to_string();
    }

    Ok(parsed)
}

/// Import Hermes sessions directly from their SQLite `state.db` stores. Mirrors
/// `import_hermes_sessions`: connect the graph, ensure indexes, load the
/// incremental turns-state, then for each discovered DB open it read-only,
/// filter sessions by the configured `allowed_sources`, apply store-aware
/// dedup (per-session `MAX(messages.id)` watermark), parse, and hand off to the
/// shared `write_parsed_session` writer.
#[cfg(feature = "sessions")]
pub async fn import_hermes_db_sessions(force: bool) -> Result<ExtractStats> {
    let settings = config::SessionsSettings::load();
    let root = get_hermes_db_root(&settings);
    let dbs = discover_hermes_dbs(&root, &settings.allowed_profiles);
    if dbs.is_empty() {
        println!("No Hermes state.db found under {}", root.display());
        return Ok(ExtractStats::default());
    }

    let semantic_config = config::SemanticConfig::load();
    let ollama = embeddings::OllamaClient::from_config(&semantic_config);
    let graph_conn = graph::connect().await?;
    graph::ensure_turn_indexes(&graph_conn).await?;

    let mut state = load_turns_state();
    let mut stats = ExtractStats::default();

    println!(
        "Scanning {} Hermes state.db store(s) under {}",
        dbs.len(),
        root.display()
    );

    use std::io::Write;
    for (db_path, namespace) in &dbs {
        let conn = match open_hermes_db_readonly(db_path) {
            Ok(c) => c,
            Err(e) => {
                stats.errors += 1;
                eprintln!("  open error for {}: {e}", db_path.display());
                continue;
            }
        };

        let session_rows = match read_hermes_db_sessions(&conn) {
            Ok(r) => r,
            Err(e) => {
                stats.errors += 1;
                eprintln!("  sessions query error for {}: {e}", db_path.display());
                continue;
            }
        };

        let dir_key = format!("hermes-db:{}", db_path.display());
        state.dirs.entry(dir_key.clone()).or_default();

        for session_row in &session_rows {
            if !hermes_db_source_allowed(&session_row.source, &settings.allowed_sources) {
                continue;
            }

            let session_id = session_row.id.clone();
            let current_max = match hermes_db_max_message_id(&conn, &session_id) {
                Ok(m) => m,
                Err(e) => {
                    stats.errors += 1;
                    eprintln!("  max-id query error for {session_id}: {e}");
                    continue;
                }
            };
            let stored_max = state
                .dirs
                .get(&dir_key)
                .and_then(|d| d.sessions.get(&session_id))
                .copied();

            if hermes_db_dedupe_skip(stored_max, current_max, force) {
                stats.sessions_skipped += 1;
                continue;
            }

            let parsed = match parse_hermes_db_session(&conn, session_row, namespace) {
                Ok(p) => p,
                Err(e) => {
                    stats.errors += 1;
                    eprintln!("  parse error for {session_id}: {e}");
                    continue;
                }
            };

            let n_turns = parsed.turns.len();
            let n_refl: usize = parsed.turns.iter().map(|t| t.reflections.len()).sum();
            let n_tc: usize = parsed.turns.iter().map(|t| t.toolcalls.len()).sum();
            let n_msgs = session_row.message_count.unwrap_or(n_turns as i64);
            print!(
                "  [{namespace}] {session_id} ({n_msgs} msg) → {n_turns} turn(s), \
                 {n_refl} refl, {n_tc} tc ... "
            );
            std::io::stdout().flush().ok();

            match write_parsed_session(&graph_conn, parsed, ollama.as_ref(), &mut stats).await {
                Ok(()) => {
                    stats.sessions_extracted += 1;
                    if let Some(m) = current_max {
                        if let Some(d) = state.dirs.get_mut(&dir_key) {
                            d.sessions.insert(session_id, m);
                        }
                        // Persist the watermark after EVERY successful session
                        // write, not just at end-of-run. A long backlog killed
                        // partway (SIGTERM/SIGKILL, timer collision, reboot)
                        // then keeps all completed sessions on the next run
                        // instead of re-importing from zero. The write is
                        // atomic (temp + rename), so the frequent saves can't
                        // corrupt turns-state.json.
                        if let Err(e) = save_turns_state(&state) {
                            eprintln!("  warn: failed to persist turns-state: {e}");
                        }
                    }
                    println!("✓");
                }
                Err(e) => {
                    stats.errors += 1;
                    println!("✗ {e}");
                }
            }
        }
    }

    save_turns_state(&state)?;

    println!();
    println!(
        "Imported {} Hermes state.db session(s) ({} skipped, {} errors)",
        stats.sessions_extracted, stats.sessions_skipped, stats.errors
    );
    println!(
        "Emitted {} turn(s), {} reflection(s), {} toolcall(s), {} embedding call(s)",
        stats.turns_emitted, stats.reflections_emitted, stats.toolcalls_emitted, stats.embed_calls
    );
    Ok(stats)
}

pub async fn search_turns(
    query: &str,
    namespaces: &[String],
    limit: usize,
    reflections: bool,
) -> Result<()> {
    let semantic_config = config::SemanticConfig::load();
    let ollama_client = embeddings::OllamaClient::from_config(&semantic_config);
    let embedding = if let Some(ref client) = ollama_client {
        client.embed(query).await.ok()
    } else {
        None
    };

    let graph_conn = graph::connect().await?;

    if reflections {
        let results = graph::search_reflections_hybrid(
            &graph_conn,
            query,
            embedding.as_deref(),
            limit,
            namespaces,
        )
        .await?;

        if results.is_empty() {
            println!("No reflections found matching: \"{query}\"");
            return Ok(());
        }

        println!("Reflections matching: \"{query}\"\n");
        for (r, score) in &results {
            let snippet = if r.text.len() > 240 {
                format!("{}...", safe_truncate(&r.text, 240))
            } else {
                r.text.clone()
            };
            println!(
                "[{score:.2}] {} (session {})",
                r.namespace,
                &r.session_id[..8.min(r.session_id.len())]
            );
            println!("  {snippet}");
            println!();
        }
        println!("{} result(s)", results.len());
    } else {
        let results =
            graph::search_turns_hybrid(&graph_conn, query, embedding.as_deref(), limit, namespaces)
                .await?;

        if results.is_empty() {
            println!("No turns found matching: \"{query}\"");
            return Ok(());
        }

        println!("Turns matching: \"{query}\"\n");
        for (t, score) in &results {
            let snippet = if t.text.len() > 240 {
                format!("{}...", safe_truncate(&t.text, 240))
            } else {
                t.text.clone()
            };
            let date = if t.timestamp.len() >= 10 {
                &t.timestamp[..10]
            } else {
                &t.timestamp
            };
            println!(
                "[{score:.2}] {} {} {} (session {})",
                t.role,
                date,
                t.namespace,
                &t.session_id[..8.min(t.session_id.len())]
            );
            println!("  {snippet}");
            println!();
        }
        println!("{} result(s)", results.len());
    }

    Ok(())
}

pub async fn list_session_costs(namespaces: &[String], limit: usize) -> Result<()> {
    let graph_conn = graph::connect().await?;
    let ns: Vec<&str> = namespaces.iter().map(String::as_str).collect();
    let filter_ns = !ns.is_empty();

    let cypher = if filter_ns {
        "MATCH (s:Session)
         WHERE s.namespace IN $namespaces AND s.deep_indexed_at IS NOT NULL
         RETURN s.session_id AS sid, s.namespace AS ns,
                coalesce(s.total_input_tokens, 0) AS in_tokens,
                coalesce(s.total_output_tokens, 0) AS out_tokens,
                coalesce(s.total_turns, 0) AS turns,
                s.first_prompt AS first_prompt, s.created_at AS created_at,
                s.summary AS summary
         ORDER BY (coalesce(s.total_input_tokens,0) + coalesce(s.total_output_tokens,0)) DESC
         LIMIT $limit"
    } else {
        "MATCH (s:Session)
         WHERE s.deep_indexed_at IS NOT NULL
         RETURN s.session_id AS sid, s.namespace AS ns,
                coalesce(s.total_input_tokens, 0) AS in_tokens,
                coalesce(s.total_output_tokens, 0) AS out_tokens,
                coalesce(s.total_turns, 0) AS turns,
                s.first_prompt AS first_prompt, s.created_at AS created_at,
                s.summary AS summary
         ORDER BY (coalesce(s.total_input_tokens,0) + coalesce(s.total_output_tokens,0)) DESC
         LIMIT $limit"
    };

    let mut result = graph_conn
        .execute(
            neo4rs::query(cypher)
                .param("namespaces", ns)
                .param("limit", limit as i64),
        )
        .await?;

    println!(
        "{:<10} {:<14} {:>10} {:>10} {:>6} {}",
        "DATE", "NAMESPACE", "IN_TOK", "OUT_TOK", "TURNS", "TITLE"
    );
    println!("{}", "-".repeat(100));

    let mut total_in: i64 = 0;
    let mut total_out: i64 = 0;
    let mut count = 0u32;
    while let Some(row) = result.next().await? {
        let sid: String = row.get("sid").unwrap_or_default();
        let _ = sid;
        let ns: String = row.get("ns").unwrap_or_default();
        let in_tok: i64 = row.get("in_tokens").unwrap_or(0);
        let out_tok: i64 = row.get("out_tokens").unwrap_or(0);
        let turns: i64 = row.get("turns").unwrap_or(0);
        let first_prompt: String = row.get("first_prompt").unwrap_or_default();
        let created_at: String = row.get("created_at").unwrap_or_default();
        let summary: String = row.get("summary").unwrap_or_default();

        let date = if created_at.len() >= 10 {
            &created_at[..10]
        } else {
            &created_at
        };
        let title_src = if !summary.is_empty() {
            &summary
        } else {
            &first_prompt
        };
        let title = if title_src.len() > 50 {
            format!("{}...", safe_truncate(title_src, 50))
        } else {
            title_src.to_string()
        };

        println!(
            "{:<10} {:<14} {:>10} {:>10} {:>6} {}",
            date, ns, in_tok, out_tok, turns, title
        );
        total_in += in_tok;
        total_out += out_tok;
        count += 1;
    }

    println!("{}", "-".repeat(100));
    println!(
        "Top {count} session(s) — totals: {total_in} input + {total_out} output tokens = {} combined",
        total_in + total_out
    );
    Ok(())
}

const ENRICHMENT_TEXT_BUDGET: usize = 8_000;
const DEFAULT_MAX_CONCEPTS_PER_SESSION: usize = 8;
const ENRICHMENT_OLLAMA_TIMEOUT_SECS: u64 = 600;
/// Fraction of the text budget reserved for the tool/file signal block.
const ENRICHMENT_SIGNAL_DIV: usize = 4;

fn enrichment_text_budget() -> usize {
    std::env::var("C0_ENRICH_TEXT_BUDGET")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(ENRICHMENT_TEXT_BUDGET)
}

/// When set (`C0_ENRICH_FULL=1`), extract over the whole session via map-reduce
/// instead of a single salience-selected window.
fn enrichment_full() -> bool {
    std::env::var("C0_ENRICH_FULL")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn enrichment_max_concepts() -> usize {
    std::env::var("C0_ENRICH_MAX_CONCEPTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_MAX_CONCEPTS_PER_SESSION)
}

fn enrichment_ollama_timeout_secs() -> u64 {
    std::env::var("C0_ENRICH_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(ENRICHMENT_OLLAMA_TIMEOUT_SECS)
}

#[derive(Debug, Clone, Default)]
pub struct EnrichStats {
    pub sessions_enriched: u32,
    pub sessions_skipped: u32,
    pub concepts_created: u32,
    pub concepts_linked: u32,
    pub errors: u32,
}

#[derive(serde::Deserialize)]
struct OllamaGenerateResponse {
    response: String,
}

async fn extract_session_concepts_ollama(
    host: &str,
    model: &str,
    text: &str,
    max_concepts: usize,
) -> Result<Vec<ExtractedConcept>> {
    let prompt = format!(
        "You are a knowledge curator. Extract up to {max_concepts} distinct technology concepts, libraries, frameworks, patterns, or methodologies discussed in this Claude Code session text.\n\n\
         Each concept: name (lowercase kebab-case, alphanumeric + hyphens, 3-60 chars), description (one sentence, max 200 chars).\n\
         Skip generic terms (database, api, code, app, stuff). Skip pronouns and one-off names.\n\n\
         Return ONLY valid JSON: {{\"concepts\":[{{\"name\":\"...\",\"description\":\"...\"}}]}}\n\n\
         Session text:\n{text}"
    );

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(
            enrichment_ollama_timeout_secs(),
        ))
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()?;

    let resp = client
        .post(format!("{host}/api/generate"))
        .json(&serde_json::json!({
            "model": model,
            "prompt": prompt,
            "stream": false,
            "format": "json"
        }))
        .send()
        .await
        .map_err(|e| {
            anyhow::anyhow!(
                "Ollama POST to {host} failed: {e:#} (source: {:?})",
                std::error::Error::source(&e)
            )
        })?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        anyhow::bail!("Ollama returned {status}: {body}");
    }

    let parsed: OllamaGenerateResponse = resp
        .json()
        .await
        .map_err(|e| anyhow::anyhow!("Failed to parse Ollama JSON: {e:#}"))?;
    parse_ollama_concepts(&parsed.response, max_concepts)
}

fn parse_ollama_concepts(raw: &str, max: usize) -> Result<Vec<ExtractedConcept>> {
    #[derive(serde::Deserialize)]
    struct R {
        #[serde(default)]
        concepts: Vec<ExtractedConcept>,
    }

    let cleaned = raw
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    let parsed: R = serde_json::from_str(cleaned)
        .map_err(|e| anyhow::anyhow!("Failed to parse Ollama concepts: {e}\nRaw: {cleaned}"))?;

    let bad = [
        "type", "system", "hook", "subtype", "empty", "none", "database", "api", "code", "app",
        "stuff", "things", "service", "domain", "generic", "term", "concept",
    ];

    let out: Vec<ExtractedConcept> = parsed
        .concepts
        .into_iter()
        .filter_map(|c| {
            let name = c.name.trim().to_lowercase().replace(' ', "-");
            if name.len() < 3 || name.len() > 60 {
                return None;
            }
            if !name.chars().all(|ch| ch.is_alphanumeric() || ch == '-') {
                return None;
            }
            if bad.iter().any(|p| name == *p) {
                return None;
            }
            let desc = c.description.trim().to_string();
            if desc.is_empty() {
                return None;
            }
            let description = if desc.len() > 220 {
                let mut end = 220;
                while !desc.is_char_boundary(end) && end > 0 {
                    end -= 1;
                }
                format!("{}...", &desc[..end])
            } else {
                desc
            };
            Some(ExtractedConcept {
                name,
                description,
                topic: crate::claude::sanitize_topic_label(c.topic.as_deref()),
            })
        })
        .take(max)
        .collect();
    Ok(out)
}

async fn extract_session_concepts(
    text: &str,
    max_concepts: usize,
    known: Option<&[String]>,
) -> Result<Vec<ExtractedConcept>> {
    let semantic_config = config::SemanticConfig::load();

    let client = LlmClient::for_task(
        &semantic_config,
        "enrichment",
        semantic_config.claude.timeout_secs,
    );

    if client.provider_name() == "ollama" {
        let model_override = std::env::var("C0_ENRICH_MODEL").ok();
        let model = model_override.unwrap_or_else(|| client.model.clone());
        // The Ollama enrichment path does not emit topic labels; per-topic
        // routing degrades gracefully to source-namespace fallback here.
        return extract_session_concepts_ollama(
            &semantic_config.ollama_host,
            &model,
            text,
            max_concepts,
        )
        .await;
    }

    match known {
        Some(vocab) => {
            client
                .extract_session_concepts_with_topics(text, max_concepts, vocab)
                .await
        }
        None => client.extract_session_concepts(text, max_concepts).await,
    }
}

/// Collapse a string to a single capped line for the signal block.
fn truncate_for_signal(s: &str, max: usize) -> String {
    let one_line = s.replace('\n', " ");
    if one_line.len() <= max {
        return one_line;
    }
    let mut end = max;
    while !one_line.is_char_boundary(end) && end > 0 {
        end -= 1;
    }
    format!("{}…", &one_line[..end])
}

/// Build the tool/file signal block: touched files and run commands carry dense
/// library/framework/tool names that prose often omits.
fn build_signal_block(files: &[String], commands: &[String], cap: usize) -> String {
    if cap == 0 || (files.is_empty() && commands.is_empty()) {
        return String::new();
    }
    let mut block = String::new();
    if !files.is_empty() {
        block.push_str("[files touched]\n");
        for path in files {
            let line = format!("- {path}\n");
            if block.len() + line.len() > cap {
                break;
            }
            block.push_str(&line);
        }
    }
    if !commands.is_empty() && block.len() < cap {
        block.push_str("[commands run]\n");
        for cmd in commands {
            let line = format!("- {}\n", truncate_for_signal(cmd, 120));
            if block.len() + line.len() > cap {
                break;
            }
            block.push_str(&line);
        }
    }
    block
}

/// Pick the most concept-bearing turns to fill `budget`, returning their indices
/// in chronological order. Ranks by similarity to the session centroid (most
/// representative turns), boosting turns that ran tools and the opening turn
/// (which usually states the task). Falls back to chronological fill when no
/// turn embeddings exist.
fn select_salient_turn_indices(turns: &[EnrichmentTurn], budget: usize) -> Vec<usize> {
    // Separator + role-label overhead per turn ("\n---\n[role]\n").
    const PER_TURN_OVERHEAD: usize = 12;

    let dim = turns
        .iter()
        .find_map(|t| t.embedding.as_ref().map(Vec::len))
        .unwrap_or(0);

    // No embeddings: replicate the original chronological-fill behaviour.
    if dim == 0 {
        let mut used = 0usize;
        let mut chosen = Vec::new();
        for (i, t) in turns.iter().enumerate() {
            let cost = t.text.len() + PER_TURN_OVERHEAD;
            if used + cost > budget && !chosen.is_empty() {
                break;
            }
            chosen.push(i);
            used += cost;
        }
        return chosen;
    }

    // Centroid over embedded turns.
    let mut centroid = vec![0f32; dim];
    let mut n = 0f32;
    for t in turns {
        if let Some(emb) = &t.embedding
            && emb.len() == dim
        {
            for (c, v) in centroid.iter_mut().zip(emb) {
                *c += v;
            }
            n += 1.0;
        }
    }
    if n > 0.0 {
        for c in &mut centroid {
            *c /= n;
        }
    }

    let mut scored: Vec<(usize, f32)> = turns
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let mut score = match &t.embedding {
                Some(emb) if emb.len() == dim => embeddings::cosine_similarity(emb, &centroid),
                // Short turns are unembedded; keep them eligible but low-priority.
                _ => 0.3,
            };
            if t.tool_use_count > 0 {
                score += 0.15;
            }
            if i == 0 && t.role.eq_ignore_ascii_case("user") {
                score += 0.25;
            }
            (i, score)
        })
        .collect();

    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut used = 0usize;
    let mut chosen = Vec::new();
    for (i, _) in scored {
        let cost = turns[i].text.len() + PER_TURN_OVERHEAD;
        // Always keep at least one turn; otherwise pack within budget.
        if used + cost > budget && !chosen.is_empty() {
            continue;
        }
        chosen.push(i);
        used += cost;
    }
    chosen.sort_unstable();
    chosen
}

/// Assemble the single-window enrichment text: summary seed + tool/file signal +
/// salience-selected turns, with reflections appended if room remains.
fn build_enrichment_text(inputs: &EnrichmentInputs, budget: usize) -> String {
    let signal = build_signal_block(
        &inputs.files,
        &inputs.commands,
        budget / ENRICHMENT_SIGNAL_DIV,
    );

    let mut sections: Vec<String> = Vec::new();
    if let Some(summary) = &inputs.summary {
        sections.push(format!("[summary]\n{}", truncate_for_signal(summary, 400)));
    }
    if !signal.is_empty() {
        sections.push(signal.trim_end().to_string());
    }

    let reserved: usize = sections.iter().map(|s| s.len() + 5).sum();
    let turn_budget = budget.saturating_sub(reserved);

    for i in select_salient_turn_indices(&inputs.turns, turn_budget) {
        let t = &inputs.turns[i];
        sections.push(format!("[{}]\n{}", t.role, t.text));
    }

    let mut text = sections.join("\n---\n");

    if text.len() < budget {
        for refl in &inputs.reflections {
            if text.len() >= budget {
                break;
            }
            text.push_str("\n---\n[thinking]\n");
            text.push_str(refl);
        }
    }

    if text.len() > budget {
        let mut end = budget;
        while !text.is_char_boundary(end) && end > 0 {
            end -= 1;
        }
        text.truncate(end);
    }
    text
}

/// Full-coverage map-reduce: chunk every turn chronologically into budget-sized
/// windows, extract concepts from each, and merge deduped by name.
async fn extract_concepts_full(
    inputs: &EnrichmentInputs,
    budget: usize,
    max_concepts: usize,
    known: Option<&[String]>,
) -> Result<Vec<ExtractedConcept>> {
    let signal = build_signal_block(
        &inputs.files,
        &inputs.commands,
        budget / ENRICHMENT_SIGNAL_DIV,
    );

    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::new();
    for t in &inputs.turns {
        let piece = format!("[{}]\n{}", t.role, t.text);
        if !cur.is_empty() && cur.len() + piece.len() + 5 > budget {
            chunks.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push_str("\n---\n");
        }
        cur.push_str(&piece);
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }

    // Prepend the tool/file signal to the first chunk for shared context.
    if !signal.is_empty() {
        match chunks.first_mut() {
            Some(first) => *first = format!("{signal}\n---\n{first}"),
            None => chunks.push(signal),
        }
    }

    let total = chunks.len();
    let mut merged: Vec<ExtractedConcept> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (i, chunk) in chunks.iter().enumerate() {
        if chunk.trim().is_empty() {
            continue;
        }
        match extract_session_concepts(chunk, max_concepts, known).await {
            Ok(concepts) => {
                for c in concepts {
                    if seen.insert(c.name.clone()) {
                        merged.push(c);
                    }
                }
            }
            Err(e) => eprintln!("  chunk {}/{total} extraction failed: {e}", i + 1),
        }
    }
    Ok(merged)
}

/// Fetch a session's enrichment inputs and extract concepts, choosing the
/// salience-window or full map-reduce strategy. Returns the concepts plus the
/// character count fed to the model (0 means there was nothing to enrich).
async fn extract_concepts_for_session(
    graph_conn: &neo4rs::Graph,
    session_id: &str,
    budget: usize,
    max_concepts: usize,
    known: Option<&[String]>,
) -> Result<(Vec<ExtractedConcept>, usize)> {
    let inputs = graph::get_session_enrichment_inputs(graph_conn, session_id).await?;
    if inputs.turns.is_empty() && inputs.reflections.is_empty() {
        return Ok((Vec::new(), 0));
    }

    if enrichment_full() {
        let total: usize = inputs.turns.iter().map(|t| t.text.len()).sum();
        let concepts = extract_concepts_full(&inputs, budget, max_concepts, known).await?;
        Ok((concepts, total))
    } else {
        let text = build_enrichment_text(&inputs, budget);
        if text.trim().is_empty() {
            return Ok((Vec::new(), 0));
        }
        let len = text.len();
        let concepts = extract_session_concepts(&text, max_concepts, known).await?;
        Ok((concepts, len))
    }
}

/// Assemble the controlled namespace vocabulary for per-topic routing, scoped
/// to the session's OWN namespace ancestry via `config::resolve_namespaces`
/// (self, parent chain, and `global`) UNION the configured
/// `[extraction.routing]` `known_namespaces` allow-list, deduplicated
/// (case-insensitive).
///
/// `session_cwd` should be the session's own recorded working directory (see
/// `Session.cwd` in graph.rs), so the ancestry walk is anchored on the
/// project the session actually belongs to rather than the invoking
/// process's cwd — batch enrichment and `--session <id>` calls may run from
/// an unrelated directory. Pass `None` when the session has no recorded cwd.
///
/// This is deliberately NOT sourced from the whole graph: offering a peer
/// project's namespace as vocab is exactly what let a drifting session route a
/// concept into another project. Ancestry + allow-list is the only set the
/// classifier ever sees, and [`route_namespace`] is constrained to the same
/// set, so cross-project writes are impossible by construction.
fn known_namespace_vocabulary(
    namespace: &str,
    session_cwd: Option<&Path>,
    routing: &config::RoutingConfig,
) -> Vec<String> {
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut vocab: Vec<String> = Vec::new();
    let mut push = |ns: &str| {
        let key = ns.to_lowercase();
        if !ns.is_empty() && seen.insert(key) {
            vocab.push(ns.to_string());
        }
    };
    for ns in config::resolve_namespaces(namespace, session_cwd) {
        push(&ns);
    }
    for ns in &routing.known_namespaces {
        push(ns);
    }
    vocab
}

pub async fn enrich_session(session_id: &str, namespace: &str, force: bool) -> Result<EnrichStats> {
    let graph_conn = graph::connect().await?;
    let semantic_config = config::SemanticConfig::load();
    let extraction = config::ExtractionConfig::load();
    let ollama = embeddings::OllamaClient::from_config(&semantic_config);

    let mut stats = EnrichStats::default();

    let mut r = graph_conn
        .execute(
            neo4rs::query(
                "MATCH (s:Session {session_id: $id})
                 RETURN s.enriched_at AS enriched_at, s.deep_indexed_at AS deep_at, s.cwd AS cwd",
            )
            .param("id", session_id),
        )
        .await?;
    let mut session_cwd: Option<String> = None;
    if let Some(row) = r.next().await? {
        session_cwd = row.get("cwd").ok().filter(|c: &String| !c.is_empty());
        if !force {
            let enriched: Option<String> = row.get("enriched_at").ok();
            let deep: Option<String> = row.get("deep_at").ok();
            if let (Some(e), Some(d)) = (enriched.as_ref(), deep.as_ref()) {
                if e >= d {
                    stats.sessions_skipped += 1;
                    println!("Skipped {session_id} (already enriched). Use --force to re-enrich.");
                    return Ok(stats);
                }
            }
        }
    }

    let vocab = if extraction.routing.enabled {
        known_namespace_vocabulary(
            namespace,
            session_cwd.as_deref().map(Path::new),
            &extraction.routing,
        )
    } else {
        Vec::new()
    };
    let known = extraction.routing.enabled.then_some(vocab.as_slice());

    let (concepts, text_len) = match extract_concepts_for_session(
        &graph_conn,
        session_id,
        enrichment_text_budget(),
        enrichment_max_concepts(),
        known,
    )
    .await
    {
        Ok(v) => v,
        Err(e) => {
            stats.errors += 1;
            eprintln!("  LLM extraction failed: {e}");
            return Ok(stats);
        }
    };

    if text_len == 0 {
        println!("Session {session_id} has no text to enrich.");
        stats.sessions_skipped += 1;
        return Ok(stats);
    }

    let mode = if enrichment_full() { " [full]" } else { "" };
    println!("Enriching session {session_id} ({text_len} chars of text{mode})");

    println!("  extracted {} concept(s)", concepts.len());

    for concept in &concepts {
        let target_ns = if extraction.routing.enabled {
            route_namespace(concept.topic.as_deref(), namespace, &vocab)
        } else {
            namespace.to_string()
        };

        let embedding = if let Some(ref client) = ollama {
            client
                .embed(&format!("{}: {}", concept.name, concept.description))
                .await
                .ok()
        } else {
            None
        };

        if let Err(e) = graph::add_concept(
            &graph_conn,
            &concept.name,
            &target_ns,
            Some(&concept.description),
            Some("session-enrichment"),
            None,
            embedding.as_deref(),
            None,
        )
        .await
        {
            eprintln!("  failed to add concept {}: {e}", concept.name);
            stats.errors += 1;
            continue;
        }
        stats.concepts_created += 1;

        if let Err(e) =
            graph::link_concept_to_session(&graph_conn, &concept.name, &target_ns, session_id, 1)
                .await
        {
            eprintln!("  failed to link concept {}: {e}", concept.name);
            stats.errors += 1;
            continue;
        }
        stats.concepts_linked += 1;
        if extraction.routing.enabled && target_ns != namespace {
            println!(
                "  • [{target_ns}] {} — {}",
                concept.name, concept.description
            );
        } else {
            println!("  • {} — {}", concept.name, concept.description);
        }
    }

    graph::mark_session_enriched(&graph_conn, session_id, stats.concepts_linked as i64).await?;
    stats.sessions_enriched += 1;

    println!(
        "  ✓ {} concepts linked, {} errors",
        stats.concepts_linked, stats.errors
    );
    Ok(stats)
}

pub async fn enrich_all(namespaces: &[String], limit: usize, force: bool) -> Result<EnrichStats> {
    let graph_conn = graph::connect().await?;
    let semantic_config = config::SemanticConfig::load();
    let extraction = config::ExtractionConfig::load();
    let ollama = embeddings::OllamaClient::from_config(&semantic_config);

    let session_ids = if force {
        let mut result = graph_conn
            .execute(
                neo4rs::query(
                    "MATCH (s:Session)
                 WHERE s.deep_indexed_at IS NOT NULL
                   AND ($all_ns OR s.namespace IN $namespaces)
                 RETURN s.session_id AS id, s.namespace AS ns, s.cwd AS cwd
                 ORDER BY s.deep_indexed_at DESC
                 LIMIT $limit",
                )
                .param(
                    "namespaces",
                    namespaces.iter().map(String::as_str).collect::<Vec<_>>(),
                )
                .param("all_ns", namespaces.is_empty())
                .param("limit", limit as i64),
            )
            .await?;
        let mut out = Vec::new();
        while let Some(row) = result.next().await? {
            let id: String = row.get("id").unwrap_or_default();
            let ns: String = row.get("ns").unwrap_or_default();
            let cwd: String = row.get("cwd").unwrap_or_default();
            if !id.is_empty() {
                out.push((id, ns, cwd));
            }
        }
        out
    } else {
        let ids = graph::get_unenriched_sessions(&graph_conn, namespaces, limit).await?;
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let mut r = graph_conn
                .execute(
                    neo4rs::query(
                        "MATCH (s:Session {session_id: $id}) RETURN s.namespace AS ns, s.cwd AS cwd",
                    )
                    .param("id", id.as_str()),
                )
                .await?;
            if let Some(row) = r.next().await? {
                let ns: String = row.get("ns").unwrap_or_default();
                let cwd: String = row.get("cwd").unwrap_or_default();
                out.push((id, ns, cwd));
            }
        }
        out
    };

    if session_ids.is_empty() {
        println!("No sessions to enrich.");
        return Ok(EnrichStats::default());
    }

    println!("Enriching {} session(s)...", session_ids.len());

    let mut total = EnrichStats::default();

    for (sid, ns, cwd) in &session_ids {
        let short = &sid[..8.min(sid.len())];
        // Vocab is scoped to THIS session's own namespace ancestry (+ allow-list),
        // recomputed per session because a batch may span namespaces. Anchored
        // on the session's own recorded cwd, not the operator's, since a batch
        // run's invoking process may sit in an unrelated directory.
        let session_cwd = (!cwd.is_empty()).then(|| Path::new(cwd.as_str()));
        let vocab = if extraction.routing.enabled {
            known_namespace_vocabulary(ns, session_cwd, &extraction.routing)
        } else {
            Vec::new()
        };
        let known = extraction.routing.enabled.then_some(vocab.as_slice());
        let (concepts, text_len) = match extract_concepts_for_session(
            &graph_conn,
            sid,
            enrichment_text_budget(),
            enrichment_max_concepts(),
            known,
        )
        .await
        {
            Ok(v) => v,
            Err(e) => {
                println!("  [{ns}] {short} ✗ extract: {e}");
                total.errors += 1;
                continue;
            }
        };

        if text_len == 0 {
            total.sessions_skipped += 1;
            continue;
        }

        let mut linked = 0u32;
        for concept in &concepts {
            let target_ns = if extraction.routing.enabled {
                route_namespace(concept.topic.as_deref(), ns, &vocab)
            } else {
                ns.clone()
            };

            let embedding = if let Some(ref client) = ollama {
                client
                    .embed(&format!("{}: {}", concept.name, concept.description))
                    .await
                    .ok()
            } else {
                None
            };
            let added = graph::add_concept(
                &graph_conn,
                &concept.name,
                &target_ns,
                Some(&concept.description),
                Some("session-enrichment"),
                None,
                embedding.as_deref(),
                None,
            )
            .await;
            if added.is_err() {
                total.errors += 1;
                continue;
            }
            total.concepts_created += 1;
            if graph::link_concept_to_session(&graph_conn, &concept.name, &target_ns, sid, 1)
                .await
                .is_ok()
            {
                linked += 1;
                total.concepts_linked += 1;
            }
        }

        graph::mark_session_enriched(&graph_conn, sid, i64::from(linked)).await?;
        total.sessions_enriched += 1;
        println!("  [{ns}] {short} ({text_len} chars) ✓ {linked} concept(s)");
    }

    println!();
    println!(
        "Enriched {} session(s), {} concepts linked, {} errors, {} skipped",
        total.sessions_enriched, total.concepts_linked, total.errors, total.sessions_skipped
    );
    Ok(total)
}

#[cfg(test)]
mod truncation_tests {
    use super::safe_truncate;

    #[test]
    fn returns_input_unchanged_when_within_limit() {
        assert_eq!(safe_truncate("hello", 5), "hello");
        assert_eq!(safe_truncate("hi", 500), "hi");
        assert_eq!(safe_truncate("", 10), "");
    }

    #[test]
    fn cuts_ascii_at_the_exact_byte_offset() {
        assert_eq!(safe_truncate("abcdefghij", 4), "abcd");
    }

    #[test]
    fn walks_back_when_offset_lands_inside_a_multibyte_char() {
        // "🙏" is 4 bytes (1..5); a cut at 2 must retreat to the boundary at 1.
        assert_eq!(safe_truncate("a🙏b", 2), "a");
        assert_eq!(safe_truncate("a🙏b", 4), "a");
        assert_eq!(safe_truncate("a🙏b", 5), "a🙏");
    }

    #[test]
    fn emoji_straddling_the_500_byte_prompt_cap_does_not_panic() {
        // Regression for the c0 sessions index crash: byte 500 fell inside a
        // multi-byte char of a session's first prompt (issue #65).
        let prompt = format!("{}🙏 and more text", "x".repeat(497));
        let cut = safe_truncate(&prompt, 500);
        assert_eq!(cut, "x".repeat(497));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod enrichment_tests {
    use super::*;

    fn turn(role: &str, text: &str, tools: i64, emb: Option<Vec<f32>>) -> EnrichmentTurn {
        EnrichmentTurn {
            role: role.to_string(),
            text: text.to_string(),
            tool_use_count: tools,
            embedding: emb,
        }
    }

    #[test]
    fn truncate_for_signal_collapses_and_caps() {
        assert_eq!(truncate_for_signal("a\nb c", 10), "a b c");
        let t = truncate_for_signal("abcdefghij", 5);
        assert!(t.starts_with("abcde") && t.ends_with('…'));
    }

    #[test]
    fn signal_block_lists_files_and_commands_within_cap() {
        let files = vec!["src/main.rs".to_string(), "Cargo.toml".to_string()];
        let cmds = vec!["cargo build".to_string()];
        let block = build_signal_block(&files, &cmds, 200);
        assert!(block.contains("[files touched]"));
        assert!(block.contains("src/main.rs"));
        assert!(block.contains("[commands run]"));
        assert!(block.contains("cargo build"));

        // A zero cap yields nothing.
        assert_eq!(build_signal_block(&files, &cmds, 0), "");
    }

    #[test]
    fn salience_without_embeddings_is_chronological_fill() {
        let turns = vec![
            turn("user", "first", 0, None),
            turn("assistant", "second", 0, None),
            turn("user", "third", 0, None),
        ];
        // Generous budget keeps every turn, in order.
        assert_eq!(select_salient_turn_indices(&turns, 10_000), vec![0, 1, 2]);
    }

    fn scratch_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "c0-derive-ns-{}-{}-{label}",
            std::process::id(),
            label.len()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    fn encode(path: &Path) -> String {
        path.to_string_lossy().replace('/', "-")
    }

    #[test]
    fn decodes_directories_containing_literal_hyphens() {
        let root = scratch_dir("hyphen");
        let project = root.join("solution-architect").join("reserve-padel");
        std::fs::create_dir_all(&project).expect("create project");

        let decoded = decode_project_dir(&encode(&project)).expect("resolves");
        assert_eq!(decoded, project);

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn walks_up_to_the_nearest_c0_config() {
        let root = scratch_dir("walkup");
        let project = root.join("reserve-padel");
        let worktree = project.join("repo").join("main");
        std::fs::create_dir_all(&worktree).expect("create worktree");
        std::fs::create_dir_all(project.join(".c0")).expect("create .c0");
        std::fs::write(
            project.join(".c0/config.toml"),
            "namespace = \"reserve-padel\"\n",
        )
        .expect("write config");

        assert_eq!(derive_namespace(&encode(&worktree)), "reserve-padel");

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn falls_back_to_real_basename_without_a_config() {
        let root = scratch_dir("basename");
        let project = root.join("cocokind-vbt");
        std::fs::create_dir_all(&project).expect("create project");

        assert_eq!(derive_namespace(&encode(&project)), "cocokind-vbt");

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn unresolvable_paths_keep_legacy_behaviour() {
        assert_eq!(
            derive_namespace("-home-douglasjordan-does-not-exist-anywhere"),
            "anywhere"
        );
    }

    #[test]
    fn salience_keeps_at_least_one_turn_when_over_budget() {
        let turns = vec![turn("user", &"x".repeat(500), 0, None)];
        let picked = select_salient_turn_indices(&turns, 10);
        assert_eq!(picked, vec![0]);
    }

    #[test]
    fn salience_ranks_representative_turns_first() {
        // Centroid sits near [1,0]; the off-axis turn should be dropped first
        // when the budget only fits two of the three turns.
        let turns = vec![
            turn("user", &"a".repeat(100), 0, Some(vec![1.0, 0.0])),
            turn("assistant", &"b".repeat(100), 0, Some(vec![0.9, 0.1])),
            turn("assistant", &"c".repeat(100), 0, Some(vec![0.0, 1.0])),
        ];
        let picked = select_salient_turn_indices(&turns, 230);
        assert!(picked.contains(&0));
        assert!(!picked.contains(&2));
        // Output stays chronological.
        let mut sorted = picked.clone();
        sorted.sort_unstable();
        assert_eq!(picked, sorted);
    }

    fn write_hermes_fixture(dir: &Path, session_id: &str, workspace: &str) -> PathBuf {
        // A minimal Hermes webui session store (.json): rich `messages` +
        // sibling `tool_calls`, matching the live on-disk shape.
        let doc = serde_json::json!({
            "session_id": session_id,
            "title": "Fixture session",
            "workspace": workspace,
            "model": "claude-opus-4-8",
            "model_provider": "anthropic",
            "created_at": 1_787_082_467.6_f64,
            "updated_at": 1_787_083_725.7_f64,
            "messages": [
                {
                    "role": "user",
                    "content": "hello there, please help",
                    "timestamp": 1_787_082_467.6_f64
                },
                {
                    "role": "assistant",
                    "content": "On it — let me look.",
                    "timestamp": 1_787_082_470.0_f64,
                    "reasoning_content": "The user wants help; I'll run a command.",
                    "tool_calls": [
                        {
                            "id": "toolu_abc123",
                            "call_id": "toolu_abc123",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": "{\"command\": \"ls -la /tmp\"}"
                            }
                        },
                        {
                            "id": "toolu_def456",
                            "call_id": "toolu_def456",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": "{\"path\": \"/etc/hosts\"}"
                            }
                        }
                    ]
                },
                {
                    "role": "tool",
                    "content": "total 0\ndrwxr-xr-x ...",
                    "timestamp": 1_787_082_471.0_f64,
                    "tool_call_id": "toolu_abc123",
                    "tool_name": "terminal"
                }
            ],
            "tool_calls": []
        });
        let path = dir.join(format!("{session_id}.json"));
        std::fs::write(&path, serde_json::to_string(&doc).expect("serialize")).expect("write");
        path
    }

    #[test]
    fn parses_hermes_session_into_turn_model() {
        let root = scratch_dir("hermes-basic");
        let workspace = root.join("myproj");
        std::fs::create_dir_all(&workspace).expect("create workspace");
        let path = write_hermes_fixture(&root, "sess_hermes_1", workspace.to_str().unwrap());

        let parsed = parse_hermes_session(&path).expect("parse");

        assert_eq!(parsed.session_id, "sess_hermes_1");
        // Namespace derives from the Hermes workspace leaf folder.
        assert_eq!(parsed.namespace, "myproj");
        assert_eq!(parsed.cwd, workspace.to_str().unwrap());
        assert_eq!(parsed.turns.len(), 3);

        // First user prompt is captured.
        assert_eq!(parsed.first_prompt, "hello there, please help");
        assert_eq!(parsed.turns[0].role, "user");
        assert_eq!(parsed.turns[0].text, "hello there, please help");
        assert!(!parsed.turns[0].timestamp.is_empty());

        // Assistant turn: model, reasoning->reflection, two tool calls.
        let asst = &parsed.turns[1];
        assert_eq!(asst.role, "assistant");
        assert_eq!(asst.model.as_deref(), Some("claude-opus-4-8"));
        assert_eq!(asst.reflections.len(), 1);
        assert_eq!(
            asst.reflections[0].text,
            "The user wants help; I'll run a command."
        );
        assert_eq!(asst.tool_use_count, 2);
        assert_eq!(asst.toolcalls.len(), 2);
        assert_eq!(asst.toolcalls[0].name, "terminal");
        assert_eq!(
            asst.toolcalls[0].bash.as_ref().map(|b| b.cmd.as_str()),
            Some("ls -la /tmp")
        );
        // read_file registers a file touch.
        assert_eq!(asst.toolcalls[1].name, "read_file");
        assert_eq!(asst.toolcalls[1].file_touches.len(), 1);
        assert_eq!(asst.toolcalls[1].file_touches[0].path, "/etc/hosts");
        assert_eq!(asst.toolcalls[1].file_touches[0].action, "read");

        // Tool result turn preserved as its own turn.
        assert_eq!(parsed.turns[2].role, "tool");

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn hermes_graph_identity_ignores_colliding_internal_session_id() {
        // Two distinct files (different filenames) whose documents declare
        // the SAME internal session_id. The graph identity must come from
        // the filename, not the document body, so the two files can never
        // MERGE onto the same Session/Turn node and wipe each other via
        // graph::delete_session_turns().
        let root = scratch_dir("hermes-id-collision");
        let workspace = root.join("myproj");
        std::fs::create_dir_all(&workspace).expect("create workspace");

        let path_a = write_hermes_fixture(&root, "dup_session", workspace.to_str().unwrap());
        let path_b = root.join("other_filename.json");
        std::fs::rename(&path_a, &path_b).expect("rename to distinct filename");
        let path_a = write_hermes_fixture(&root, "dup_session", workspace.to_str().unwrap());

        let identity_a = parse_hermes_session(&path_a).expect("parse a").session_id;
        let identity_b = parse_hermes_session(&path_b).expect("parse b").session_id;

        assert_ne!(
            identity_a, identity_b,
            "files with distinct filenames must never resolve to the same graph identity, \
             even when their document bodies share an internal session_id"
        );
        assert_eq!(identity_a, hermes_file_session_id(&path_a));
        assert_eq!(identity_b, hermes_file_session_id(&path_b));
        assert_eq!(identity_b, "other_filename");

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn hermes_dedupe_decision_skip_key_matches_store_key() {
        let root = scratch_dir("hermes-dedupe-decision");
        std::fs::create_dir_all(&root).expect("create root");
        let path = write_hermes_fixture(&root, "sess_dedupe", root.to_str().unwrap());

        let mut dir_state = TurnsDirState::default();

        let first = hermes_dedupe_decision(&dir_state, &path, false).expect("resolves an id");
        assert!(!first.skip, "a never-seen file must not be skipped");

        // Mirror the loop's post-write store step exactly: insert under the
        // decision's own session_id, the same field used for the lookup.
        dir_state.sessions.insert(
            first.session_id.clone(),
            first.current_mtime.expect("mtime"),
        );

        let second = hermes_dedupe_decision(&dir_state, &path, false).expect("resolves an id");
        assert_eq!(
            first.session_id, second.session_id,
            "the skip-check lookup key and the post-write store key must be identical"
        );
        assert!(
            second.skip,
            "an unchanged file must be skipped without reading/parsing it"
        );

        let forced = hermes_dedupe_decision(&dir_state, &path, true).expect("resolves an id");
        assert!(
            !forced.skip,
            "force must bypass the skip even when mtime is unchanged"
        );

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn hermes_namespace_honours_c0_config_chain() {
        let root = scratch_dir("hermes-ns");
        let project = root.join("reserve-padel");
        let workspace = project.join("repo").join("main");
        std::fs::create_dir_all(&workspace).expect("create workspace");
        std::fs::create_dir_all(project.join(".c0")).expect("create .c0");
        std::fs::write(
            project.join(".c0/config.toml"),
            "namespace = \"reserve-padel\"\n",
        )
        .expect("write config");

        let path = write_hermes_fixture(&root, "sess_hermes_2", workspace.to_str().unwrap());
        let parsed = parse_hermes_session(&path).expect("parse");
        assert_eq!(parsed.namespace, "reserve-padel");

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn hermes_namespace_prefers_profile_over_workspace_leaf() {
        // A session run from ~/workspace (leaf "workspace") under profile
        // "rosie" must land in namespace "rosie", not the workspace leaf.
        let root = scratch_dir("hermes-ns-profile");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).expect("create workspace");
        let path = write_hermes_fixture(&root, "sess_profile", workspace.to_str().unwrap());
        // Inject the Hermes `profile` field into the on-disk document.
        let mut doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("read"))
                .expect("parse fixture");
        doc["profile"] = serde_json::json!("rosie");
        std::fs::write(&path, serde_json::to_string(&doc).expect("serialize")).expect("write");

        let parsed = parse_hermes_session(&path).expect("parse");
        assert_eq!(parsed.namespace, "rosie");
        assert_eq!(parsed.profile.as_deref(), Some("rosie"));
        // Workspace/cwd is unchanged — only the source namespace is profile-driven.
        assert_eq!(parsed.cwd, workspace.to_str().unwrap());

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn hermes_namespace_falls_back_to_workspace_when_profile_absent() {
        // No `profile` field -> keep the legacy workspace-leaf-derived namespace.
        let root = scratch_dir("hermes-ns-noprofile");
        let workspace = root.join("myproj");
        std::fs::create_dir_all(&workspace).expect("create workspace");
        let path = write_hermes_fixture(&root, "sess_noprofile", workspace.to_str().unwrap());

        // Sanity: the fixture writes no `profile` key.
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("read"))
                .expect("parse fixture");
        assert!(doc.get("profile").is_none());

        let parsed = parse_hermes_session(&path).expect("parse");
        assert_eq!(parsed.namespace, "myproj");
        assert_eq!(parsed.profile, None);

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn hermes_namespace_falls_back_when_profile_empty() {
        // An empty/whitespace `profile` must not override the workspace-derived
        // namespace.
        let root = scratch_dir("hermes-ns-emptyprofile");
        let workspace = root.join("myproj");
        std::fs::create_dir_all(&workspace).expect("create workspace");
        let path = write_hermes_fixture(&root, "sess_emptyprofile", workspace.to_str().unwrap());
        let mut doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("read"))
                .expect("parse fixture");
        doc["profile"] = serde_json::json!("   ");
        std::fs::write(&path, serde_json::to_string(&doc).expect("serialize")).expect("write");

        let parsed = parse_hermes_session(&path).expect("parse");
        assert_eq!(parsed.namespace, "myproj");
        assert_eq!(parsed.profile, None);

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn namespace_for_path_maps_home_to_global() {
        let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("/home"));
        assert_eq!(namespace_for_path(&home), "global");
    }

    #[test]
    fn enrichment_text_includes_summary_and_signal() {
        let inputs = EnrichmentInputs {
            summary: Some("Refactor enrichment selection".to_string()),
            turns: vec![turn("user", "let's optimize the enrichment", 0, None)],
            reflections: vec![],
            files: vec!["src/sessions.rs".to_string()],
            commands: vec!["cargo test".to_string()],
        };
        let text = build_enrichment_text(&inputs, 8_000);
        assert!(text.contains("[summary]"));
        assert!(text.contains("Refactor enrichment selection"));
        assert!(text.contains("src/sessions.rs"));
        assert!(text.contains("let's optimize"));
        assert!(text.len() <= 8_000);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod route_namespace_tests {
    use super::{known_namespace_vocabulary, route_namespace};
    use crate::config::RoutingConfig;

    /// The controlled set a session may route into: its own ancestry
    /// (self `reserve-padel` + parent `solution-architect` + `global`) plus
    /// one explicitly allow-listed cross-cutting bucket (`reference`). Never
    /// contains a peer project namespace (`homeschool`, `some-other-client`).
    fn allowed() -> Vec<String> {
        vec![
            "reserve-padel".to_string(),
            "solution-architect".to_string(),
            "global".to_string(),
            "reference".to_string(),
        ]
    }

    #[test]
    fn no_topic_falls_back_to_source() {
        assert_eq!(
            route_namespace(None, "reserve-padel", &allowed()),
            "reserve-padel"
        );
        assert_eq!(
            route_namespace(Some(""), "reserve-padel", &allowed()),
            "reserve-padel"
        );
        assert_eq!(
            route_namespace(Some("   "), "reserve-padel", &allowed()),
            "reserve-padel"
        );
    }

    #[test]
    fn topic_naming_own_source_namespace_routes_there() {
        assert_eq!(
            route_namespace(Some("reserve-padel"), "reserve-padel", &allowed()),
            "reserve-padel"
        );
    }

    #[test]
    fn topic_naming_a_parent_namespace_routes_there() {
        // "which of MY ancestor buckets does this belong in": a concept the
        // classifier tags with the parent namespace is written into the parent,
        // which is already searched via the ancestry walk.
        assert_eq!(
            route_namespace(Some("solution-architect"), "reserve-padel", &allowed()),
            "solution-architect"
        );
        assert_eq!(
            route_namespace(Some("global"), "reserve-padel", &allowed()),
            "global"
        );
    }

    #[test]
    fn topic_naming_an_allow_listed_bucket_routes_there() {
        assert_eq!(
            route_namespace(Some("reference"), "reserve-padel", &allowed()),
            "reference"
        );
    }

    #[test]
    fn cross_project_write_is_impossible_by_construction() {
        // THE core guarantee Doug required. A session in `reserve-padel` whose
        // conversation drifted toward another client cannot route a concept into
        // that peer project's namespace: a topic naming a NON-ancestor,
        // non-allow-listed namespace falls back to the source, never the peer.
        assert_eq!(
            route_namespace(Some("homeschool"), "reserve-padel", &allowed()),
            "reserve-padel"
        );
        assert_eq!(
            route_namespace(Some("some-other-client"), "reserve-padel", &allowed()),
            "reserve-padel"
        );
        // Even an arbitrary freshly-invented label cannot mint outside ancestry.
        assert_eq!(
            route_namespace(Some("brand-new-topic"), "reserve-padel", &allowed()),
            "reserve-padel"
        );
    }

    #[test]
    fn allowed_match_is_case_insensitive_and_returns_canonical_form() {
        // The classifier may upper-case; we snap to the canonical stored form.
        assert_eq!(
            route_namespace(Some("SOLUTION-ARCHITECT"), "reserve-padel", &allowed()),
            "solution-architect"
        );
        assert_eq!(
            route_namespace(Some("Reference"), "reserve-padel", &allowed()),
            "reference"
        );
    }

    #[test]
    fn empty_allowed_set_always_falls_back_to_source() {
        let empty: Vec<String> = Vec::new();
        assert_eq!(
            route_namespace(Some("solution-architect"), "reserve-padel", &empty),
            "reserve-padel"
        );
        assert_eq!(
            route_namespace(Some("anything"), "reserve-padel", &empty),
            "reserve-padel"
        );
    }

    #[test]
    fn vocabulary_is_scoped_to_ancestry_plus_allowlist_never_peers() {
        // `known_namespace_vocabulary` for a namespace not resolvable on disk
        // falls back to [self, global]; the configured allow-list is merged in,
        // but no arbitrary peer namespace ever appears (there is no whole-graph
        // source anymore). This is the vocab half of the same guarantee.
        let routing = RoutingConfig {
            enabled: true,
            known_namespaces: vec!["reference".to_string()],
        };
        let vocab = known_namespace_vocabulary("reserve-padel-unresolved-xyz", None, &routing);
        assert!(vocab.iter().any(|n| n == "reserve-padel-unresolved-xyz"));
        assert!(vocab.iter().any(|n| n == "global"));
        assert!(vocab.iter().any(|n| n == "reference"));
        // A peer project the classifier might name is NOT offered as vocab.
        assert!(!vocab.iter().any(|n| n == "homeschool"));
    }

    #[test]
    fn vocabulary_anchors_on_session_cwd_not_process_cwd() {
        // A batch enrich run (or `--session <id>`) invokes this from wherever
        // the operator happens to be, not from the session's own project
        // directory. The ancestry walk must anchor on the session's recorded
        // `cwd`, not `std::env::current_dir()`, or a parent namespace
        // configured on disk silently drops out of the vocab.
        let root = std::env::temp_dir().join(format!("c0-vocab-cwd-anchor-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let project = root.join("reserve-padel-cwd-anchor-test");
        std::fs::create_dir_all(project.join(".c0")).expect("create .c0");
        std::fs::write(
            project.join(".c0/config.toml"),
            "namespace = \"reserve-padel-cwd-anchor-test\"\nparent_namespace = \"solution-architect-cwd-anchor-test\"\n",
        )
        .expect("write config");

        let routing = RoutingConfig {
            enabled: true,
            known_namespaces: Vec::new(),
        };

        // Anchored on the session's own cwd: the parent configured on disk
        // is found and joins the ancestry.
        let vocab = known_namespace_vocabulary(
            "reserve-padel-cwd-anchor-test",
            Some(project.as_path()),
            &routing,
        );
        assert!(
            vocab
                .iter()
                .any(|n| n == "solution-architect-cwd-anchor-test")
        );

        // No session cwd (falls back to this test process's own cwd, which is
        // nowhere near the scratch project): the `.c0` config is never found,
        // so the parent is silently absent from the vocab.
        let vocab_unanchored =
            known_namespace_vocabulary("reserve-padel-cwd-anchor-test", None, &routing);
        assert!(
            !vocab_unanchored
                .iter()
                .any(|n| n == "solution-architect-cwd-anchor-test")
        );

        std::fs::remove_dir_all(&root).ok();
    }
}

#[cfg(all(test, feature = "sessions"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod hermes_db_tests {
    use super::*;

    /// Create the minimal `sessions` + `messages` schema the adapter reads,
    /// mirroring the real Hermes `state.db` columns the adapter touches
    /// (including `active`, `compacted`, and the quoted `_compressed_summary`).
    fn create_schema(conn: &rusqlite::Connection) {
        conn.execute_batch(
            "CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                cwd TEXT,
                git_branch TEXT,
                started_at REAL NOT NULL,
                last_activity_at REAL,
                title TEXT,
                model TEXT,
                message_count INTEGER DEFAULT 0,
                archived INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT,
                tool_calls TEXT,
                tool_name TEXT,
                reasoning TEXT,
                reasoning_content TEXT,
                timestamp REAL NOT NULL,
                token_count INTEGER,
                active INTEGER NOT NULL DEFAULT 1,
                compacted INTEGER NOT NULL DEFAULT 0,
                \"_compressed_summary\" INTEGER NOT NULL DEFAULT 0
            );",
        )
        .expect("create schema");
    }

    fn insert_session(
        conn: &rusqlite::Connection,
        id: &str,
        source: &str,
        cwd: &str,
        model: &str,
    ) {
        conn.execute(
            "INSERT INTO sessions (id, source, cwd, git_branch, started_at, last_activity_at, \
             title, model, message_count, archived) \
             VALUES (?1, ?2, ?3, '', 1700000000.0, 1700000500.0, 'Fix the parser', ?4, 6, 0)",
            rusqlite::params![id, source, cwd, model],
        )
        .expect("insert session");
    }

    /// Insert a message; returns nothing — rows are keyed by AUTOINCREMENT id.
    #[allow(clippy::too_many_arguments)]
    fn insert_message(
        conn: &rusqlite::Connection,
        session_id: &str,
        role: &str,
        content: Option<&str>,
        tool_calls: Option<&str>,
        reasoning_content: Option<&str>,
        ts: f64,
        active: i64,
        compacted: i64,
        compressed_summary: i64,
    ) {
        conn.execute(
            "INSERT INTO messages (session_id, role, content, tool_calls, reasoning_content, \
             timestamp, token_count, active, compacted, \"_compressed_summary\") \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 10, ?7, ?8, ?9)",
            rusqlite::params![
                session_id,
                role,
                content,
                tool_calls,
                reasoning_content,
                ts,
                active,
                compacted,
                compressed_summary
            ],
        )
        .expect("insert message");
    }

    /// Build a fixture DB: Session A (source=tui) with the full mix of rows,
    /// and Session B (source=cron) that the default allow-list must exclude.
    fn build_fixture(conn: &rusqlite::Connection) {
        create_schema(conn);
        insert_session(conn, "sessA", "tui", "/home/kevin/proj", "opus-4");
        insert_session(conn, "sessB", "cron", "/home/kevin/proj", "opus-4");

        // Session A rows, in timestamp order.
        // 1. user prompt
        insert_message(
            conn,
            "sessA",
            "user",
            Some("Please fix the parser bug"),
            None,
            None,
            1700000001.0,
            1,
            0,
            0,
        );
        // 2. assistant with a tool_calls JSON (OpenAI shape)
        let tc = r#"[{"id":"call_1","call_id":"call_1","function":{"name":"terminal","arguments":"{\"command\":\"ls -la\"}"}}]"#;
        insert_message(
            conn,
            "sessA",
            "assistant",
            Some("Running a command"),
            Some(tc),
            None,
            1700000002.0,
            1,
            0,
            0,
        );
        // 3. assistant with reasoning_content
        insert_message(
            conn,
            "sessA",
            "assistant",
            Some("Here is my analysis"),
            None,
            Some("Let me think about the root cause carefully"),
            1700000003.0,
            1,
            0,
            0,
        );
        // 4. compacted + inactive row (must be excluded by active=1)
        insert_message(
            conn,
            "sessA",
            "assistant",
            Some("old compacted content"),
            None,
            None,
            1700000004.0,
            0,
            1,
            0,
        );
        // 5. compressed-summary artifact (active=1 but _compressed_summary=1)
        insert_message(
            conn,
            "sessA",
            "assistant",
            Some("summary artifact"),
            None,
            None,
            1700000005.0,
            1,
            0,
            1,
        );
        // 6. session_meta row (empty content, must be excluded by role filter)
        insert_message(
            conn,
            "sessA",
            "session_meta",
            Some(""),
            None,
            None,
            1700000006.0,
            1,
            0,
            0,
        );

        // Session B: one user row (only reachable if source filter fails).
        insert_message(
            conn,
            "sessB",
            "user",
            Some("cron heartbeat"),
            None,
            None,
            1700000010.0,
            1,
            0,
            0,
        );
    }

    fn fixture_db() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let conn = rusqlite::Connection::open(&path).expect("open rw");
            build_fixture(&conn);
        }
        (dir, path)
    }

    fn session_row_by_id(conn: &rusqlite::Connection, id: &str) -> HermesDbSessionRow {
        read_hermes_db_sessions(conn)
            .expect("read sessions")
            .into_iter()
            .find(|s| s.id == id)
            .expect("session present")
    }

    // (a) Path → namespace mapping is pure path logic.
    #[test]
    fn namespace_for_db_path_maps_profiles_and_default() {
        let rosie = PathBuf::from("/home/kevin/.hermes/profiles/rosie/state.db");
        assert_eq!(namespace_for_db_path(&rosie), "rosie");

        let default = PathBuf::from("/home/kevin/.hermes/state.db");
        assert_eq!(namespace_for_db_path(&default), "default");
    }

    // (b) Parsing Session A: identity, first_prompt, turn count, tool-call and
    // reasoning turns are all correct, with compacted/summary/meta excluded.
    #[test]
    fn parse_session_a_shapes_turns_correctly() {
        let (_dir, path) = fixture_db();
        let conn = open_hermes_db_readonly(&path).expect("open ro");
        let row = session_row_by_id(&conn, "sessA");

        let parsed = parse_hermes_db_session(&conn, &row, "default").expect("parse A");

        assert_eq!(parsed.session_id, "sessA");
        assert_eq!(parsed.namespace, "default");
        assert_eq!(parsed.first_prompt, "Please fix the parser bug");
        assert_eq!(parsed.cwd, "/home/kevin/proj");
        // git_branch was empty string → None.
        assert_eq!(parsed.git_branch, None);
        assert_eq!(parsed.summary.as_deref(), Some("Fix the parser"));

        // Only the 3 active, non-summary, non-meta rows survive:
        // user, assistant(tool), assistant(reasoning).
        assert_eq!(parsed.turns.len(), 3, "compacted+summary+meta excluded");

        // turn_id uses the REAL messages.id.
        assert_eq!(parsed.turns[0].turn_id, "sessA#m1");
        assert_eq!(parsed.turns[1].turn_id, "sessA#m2");
        assert_eq!(parsed.turns[2].turn_id, "sessA#m3");

        // The tool-call turn: exactly one toolcall named "terminal".
        let tool_turn = &parsed.turns[1];
        assert_eq!(tool_turn.role, "assistant");
        assert_eq!(tool_turn.toolcalls.len(), 1);
        assert_eq!(tool_turn.toolcalls[0].name, "terminal");
        assert_eq!(tool_turn.tool_use_count, 1);
        // Assistant turn carries the session model.
        assert_eq!(tool_turn.model.as_deref(), Some("opus-4"));

        // The reasoning turn yields exactly one reflection.
        let reasoning_turn = &parsed.turns[2];
        assert_eq!(reasoning_turn.reflections.len(), 1);
        assert_eq!(
            reasoning_turn.reflections[0].text,
            "Let me think about the root cause carefully"
        );
        assert_eq!(reasoning_turn.reflections[0].reflection_id, "sessA#m3#r0");

        // parent chain: m2 → m1, m3 → m2.
        assert_eq!(parsed.turns[0].parent_turn_id, None);
        assert_eq!(parsed.turns[1].parent_turn_id.as_deref(), Some("sessA#m1"));
        assert_eq!(parsed.turns[2].parent_turn_id.as_deref(), Some("sessA#m2"));
    }

    // (c) Source filtering: a discover+filter pass yields Session A (tui), not
    // Session B (cron), under the default allow-list.
    #[test]
    fn source_filter_admits_tui_excludes_cron() {
        let (_dir, path) = fixture_db();
        let conn = open_hermes_db_readonly(&path).expect("open ro");
        let allowed = config::SessionsSettings::default().allowed_sources;

        let admitted: Vec<String> = read_hermes_db_sessions(&conn)
            .expect("read sessions")
            .into_iter()
            .filter(|s| hermes_db_source_allowed(&s.source, &allowed))
            .map(|s| s.id)
            .collect();

        assert_eq!(admitted, vec!["sessA".to_string()]);
        assert!(hermes_db_source_allowed("tui", &allowed));
        assert!(!hermes_db_source_allowed("cron", &allowed));
    }

    // (d) Dedup / watermark: first pass imports A (watermark = MAX(id)); a
    // second pass with no new rows is skipped; appending one new active
    // message advances the watermark and un-skips the session. Exercises the
    // parse + dedup-decision layer directly, with NO Neo4j connection.
    #[test]
    fn dedup_watermark_skips_then_reimports_on_new_message() {
        let (_dir, path) = fixture_db();

        // First pass: nothing stored yet → not skipped, watermark is MAX(id).
        let first_max = {
            let conn = open_hermes_db_readonly(&path).expect("open ro");
            let current = hermes_db_max_message_id(&conn, "sessA")
                .expect("max id")
                .expect("has messages");
            assert!(
                !hermes_db_dedupe_skip(None, Some(current), false),
                "a never-seen session must not be skipped"
            );
            current
        };
        // MAX(id) spans ALL rows (incl. compacted/summary/meta): 6 for sessA.
        assert_eq!(first_max, 6);

        // Second pass: stored == current → skip (unless forced).
        {
            let conn = open_hermes_db_readonly(&path).expect("open ro");
            let current = hermes_db_max_message_id(&conn, "sessA")
                .expect("max id")
                .expect("has messages");
            assert_eq!(current, first_max);
            assert!(
                hermes_db_dedupe_skip(Some(first_max), Some(current), false),
                "unchanged session must be skipped"
            );
            assert!(
                !hermes_db_dedupe_skip(Some(first_max), Some(current), true),
                "force must bypass the skip"
            );
        }

        // Append one new active message → MAX(id) advances → not skipped.
        {
            let rw = rusqlite::Connection::open(&path).expect("open rw");
            insert_message(
                &rw,
                "sessA",
                "user",
                Some("a follow-up question"),
                None,
                None,
                1700000007.0,
                1,
                0,
                0,
            );
        }
        {
            let conn = open_hermes_db_readonly(&path).expect("open ro");
            let current = hermes_db_max_message_id(&conn, "sessA")
                .expect("max id")
                .expect("has messages");
            assert!(current > first_max, "new row advances the watermark");
            assert!(
                !hermes_db_dedupe_skip(Some(first_max), Some(current), false),
                "a session with a newer message must be re-imported"
            );

            // Re-parse now surfaces the appended turn (4 active turns).
            let row = session_row_by_id(&conn, "sessA");
            let parsed = parse_hermes_db_session(&conn, &row, "default").expect("re-parse");
            assert_eq!(parsed.turns.len(), 4);
            // AUTOINCREMENT ids are global: sessA rows are 1-6, sessB's row is
            // 7, so the appended sessA message lands at id 8.
            assert_eq!(parsed.turns[3].turn_id, "sessA#m8");
        }
    }

    // Discovery honours the allow-list: default profile in, unlisted profile
    // (rosie) out.
    #[test]
    fn discover_honours_profile_allowlist() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        {
            let conn = rusqlite::Connection::open(root.join("state.db")).expect("open default");
            create_schema(&conn);
        }
        let rosie_dir = root.join("profiles").join("rosie");
        std::fs::create_dir_all(&rosie_dir).expect("mk rosie");
        {
            let conn = rusqlite::Connection::open(rosie_dir.join("state.db")).expect("open rosie");
            create_schema(&conn);
        }

        // Default-only allow-list: only the default DB is discovered.
        let default_only = vec!["default".to_string()];
        let found = discover_hermes_dbs(root, &default_only);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].1, "default");

        // Opt rosie in explicitly: both appear.
        let with_rosie = vec!["default".to_string(), "rosie".to_string()];
        let found2 = discover_hermes_dbs(root, &with_rosie);
        let namespaces: Vec<&str> = found2.iter().map(|(_, ns)| ns.as_str()).collect();
        assert!(namespaces.contains(&"default"));
        assert!(namespaces.contains(&"rosie"));
    }
}
