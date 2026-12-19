use std::io::{BufRead, BufReader, Write};

use serde_json::{json, Value};

use crate::bench::BenchSummary;
use crate::client::RuntimeClient;
use crate::config::{mask_key, Config, DEFAULT_URL};
use crate::error::CliError;
use crate::sse::{parse_line, SseEvent};
use crate::{Cli, Command, ModelAction, SessionAction};

pub fn login(url: &str, api_key: &str) -> Result<(), CliError> {
    let client = RuntimeClient::new(url, Some(api_key.to_string()))?;
    // Only save a key the runtime actually accepts.
    client.get("/v1/models").map_err(|error| match error {
        CliError::Api { status: 401, message } => CliError::Config(format!(
            "the runtime rejected that API key ({message}); nothing was saved"
        )),
        other => other,
    })?;
    let saved = Config {
        url: Some(url.trim_end_matches('/').to_string()),
        api_key: Some(api_key.to_string()),
    }
    .save()?;
    println!(
        "Saved endpoint {} and API key {} to {}",
        url.trim_end_matches('/'),
        mask_key(api_key),
        saved.display()
    );
    Ok(())
}

pub fn logout() -> Result<(), CliError> {
    if Config::delete()? {
        println!("Removed the saved endpoint and API key.");
    } else {
        println!("No saved credentials to remove.");
    }
    Ok(())
}

pub fn show_config(config: &Config, cli: &Cli) -> Result<(), CliError> {
    let url = cli
        .url
        .clone()
        .or_else(|| config.url.clone())
        .unwrap_or_else(|| DEFAULT_URL.to_string());
    let api_key = cli.api_key.clone().or_else(|| config.api_key.clone());
    let path = Config::path()?;
    if cli.json {
        print_json(&json!({
            "url": url,
            "api_key": api_key.as_deref().map(mask_key),
            "config_file": path.display().to_string(),
        }));
    } else {
        println!("url:     {url}");
        println!(
            "api key: {}",
            api_key
                .as_deref()
                .map(mask_key)
                .unwrap_or_else(|| "not set".to_string())
        );
        println!("config:  {}", path.display());
    }
    Ok(())
}

pub fn execute(cli: &Cli, client: &RuntimeClient) -> Result<(), CliError> {
    match &cli.command {
        Command::Health => {
            let value = client.get("/health")?;
            if cli.json {
                print_json(&value);
            } else {
                let status = value
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                println!("{status} ({})", client.base_url());
            }
        }
        Command::Models { action } => match action {
            None => {
                let value = client.get("/v1/models")?;
                if cli.json {
                    print_json(&value);
                } else {
                    let models = value.get("data").and_then(Value::as_array);
                    match models {
                        Some(models) if !models.is_empty() => {
                            for model in models {
                                println!("{}", text_field(model, "id"));
                            }
                        }
                        _ => println!(
                            "No model is loaded. Load one with: jxcloud sessions create --model <id>"
                        ),
                    }
                }
            }
            Some(ModelAction::Pull { model, revision }) => {
                let mut body = json!({ "model": model });
                if let Some(revision) = revision {
                    body["revision"] = Value::String(revision.clone());
                }
                let value = client.post("/v1/models/download", &body)?;
                if cli.json {
                    print_json(&value);
                } else {
                    println!("model: {}", text_field(&value, "model"));
                    println!("path:  {}", text_field(&value, "path"));
                    if let Some(size) = value.get("size_bytes").and_then(Value::as_u64) {
                        println!("size:  {}", human_size(size));
                    }
                    if value.get("local").and_then(Value::as_bool) == Some(true) {
                        println!("note:  local path, nothing was downloaded");
                    }
                }
            }
        },
        Command::Hardware => {
            let value = client.get("/v1/runtime")?;
            let hardware = value.get("hardware").cloned().unwrap_or(Value::Null);
            if cli.json {
                print_json(&hardware);
            } else {
                print_hardware(&hardware);
            }
        }
        Command::Runtime => {
            let value = client.get("/v1/runtime")?;
            if cli.json {
                print_json(&value);
            } else {
                print_runtime(&value);
            }
        }
        Command::Sessions { action } => match action {
            SessionAction::List => {
                let value = client.get("/v1/sessions")?;
                if cli.json {
                    print_json(&value);
                } else {
                    match value.get("data").and_then(Value::as_array) {
                        Some(sessions) if !sessions.is_empty() => {
                            for session in sessions {
                                println!(
                                    "{}  {}  {}",
                                    text_field(session, "id"),
                                    text_field(session, "model"),
                                    text_field(session, "state")
                                );
                            }
                        }
                        _ => println!("No sessions."),
                    }
                }
            }
            SessionAction::Create { model } => {
                let value = client.post("/v1/sessions", &json!({ "model": model }))?;
                if cli.json {
                    print_json(&value);
                } else {
                    println!(
                        "Loaded {} in session {} ({})",
                        text_field(&value, "model"),
                        text_field(&value, "id"),
                        text_field(&value, "state")
                    );
                }
            }
            SessionAction::Delete { id } => {
                let value = client.delete(&format!("/v1/sessions/{id}"))?;
                if cli.json {
                    print_json(&value);
                } else {
                    println!("Deleted session {id}.");
                }
            }
        },
        Command::Chat {
            model,
            message,
            stream,
            max_tokens,
        } => chat(client, model, message, *stream, *max_tokens, cli.json)?,
        Command::Benchmark {
            model,
            requests,
            max_tokens,
            prompt,
        } => benchmark(client, model, *requests, *max_tokens, prompt, cli.json)?,
        // Handled before a client exists.
        Command::Login { .. } | Command::Logout | Command::Config => {}
    }
    Ok(())
}

fn chat(
    client: &RuntimeClient,
    model: &str,
    message: &str,
    stream: bool,
    max_tokens: u32,
    json_output: bool,
) -> Result<(), CliError> {
    let mut body = json!({
        "model": model,
        "messages": [{ "role": "user", "content": message }],
        "max_tokens": max_tokens,
    });
    if !stream {
        let value = client.post("/v1/chat/completions", &body)?;
        if json_output {
            print_json(&value);
        } else if let Some(content) = value
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
        {
            println!("{content}");
        }
        return Ok(());
    }

    body["stream"] = Value::Bool(true);
    let response = client.post_stream("/v1/chat/completions", &body)?;
    let stdout = std::io::stdout();
    let mut text = String::new();
    let mut finish_reason: Option<String> = None;
    let mut usage: Option<Value> = None;

    for line in BufReader::new(response).lines() {
        let line = line?;
        match parse_line(&line) {
            Some(SseEvent::Done) => break,
            Some(SseEvent::Data(chunk)) => {
                if let Some(error) = chunk.get("error") {
                    let message = error
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("the stream reported an error")
                        .to_string();
                    return Err(CliError::Api { status: 200, message });
                }
                if let Some(content) = chunk
                    .pointer("/choices/0/delta/content")
                    .and_then(Value::as_str)
                {
                    text.push_str(content);
                    if !json_output {
                        let mut handle = stdout.lock();
                        write!(handle, "{content}")?;
                        handle.flush()?;
                    }
                }
                if let Some(reason) = chunk
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
                {
                    finish_reason = Some(reason.to_string());
                }
                if let Some(value) = chunk.get("usage") {
                    usage = Some(value.clone());
                }
            }
            None => {}
        }
    }

    if json_output {
        print_json(&json!({
            "content": text,
            "finish_reason": finish_reason,
            "usage": usage,
        }));
    } else {
        println!();
    }
    Ok(())
}

fn benchmark(
    client: &RuntimeClient,
    model: &str,
    requests: u32,
    max_tokens: u32,
    prompt: &str,
    json_output: bool,
) -> Result<(), CliError> {
    if requests == 0 {
        return Err(CliError::Config("--requests must be at least 1".to_string()));
    }
    let mut summary = BenchSummary::default();
    for _ in 0..requests {
        let started = std::time::Instant::now();
        let value = client.post(
            "/v1/chat/completions",
            &json!({
                "model": model,
                "messages": [{ "role": "user", "content": prompt }],
                "max_tokens": max_tokens,
            }),
        )?;
        let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        let tokens = value
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64);
        summary.record(latency_ms, tokens);
    }

    if json_output {
        print_json(&json!({
            "requests": summary.count(),
            "latency_ms": {
                "mean": summary.mean_ms(),
                "min": summary.min_ms(),
                "p50": summary.p50_ms(),
                "max": summary.max_ms(),
            },
            "completion_tokens": summary.completion_tokens(),
            "tokens_per_second": summary.tokens_per_second(),
        }));
    } else {
        println!("requests:     {}", summary.count());
        println!("latency mean: {}", format_ms(summary.mean_ms()));
        println!("latency p50:  {}", format_ms(summary.p50_ms()));
        println!("latency min:  {}", format_ms(summary.min_ms()));
        println!("latency max:  {}", format_ms(summary.max_ms()));
        match summary.tokens_per_second() {
            Some(rate) => println!("output tok/s: {rate:.1}"),
            None => println!(
                "output tok/s: unavailable (the engine did not report token usage)"
            ),
        }
    }
    Ok(())
}

fn print_runtime(value: &Value) {
    println!("state:    {}", text_field(value, "state"));
    println!("engine:   {}", text_field(value, "engine"));
    println!("version:  {}", text_field(value, "version"));
    match value.get("model").filter(|model| !model.is_null()) {
        Some(model) => println!("model:    {}", text_field(model, "id")),
        None => println!("model:    none loaded"),
    }
    if let Some(capabilities) = value.get("capabilities") {
        let names = ["streaming", "embeddings", "chat_template", "requires_gpu"];
        let enabled: Vec<&str> = names
            .into_iter()
            .filter(|name| capabilities.get(*name).and_then(Value::as_bool) == Some(true))
            .collect();
        println!(
            "supports: {}",
            if enabled.is_empty() {
                "nothing reported".to_string()
            } else {
                enabled.join(", ")
            }
        );
    }
    if let Some(uptime) = value.get("uptime_seconds").and_then(Value::as_f64) {
        println!("uptime:   {uptime:.0}s");
    }
}

fn print_hardware(hardware: &Value) {
    match hardware {
        Value::Array(items) if items.iter().all(Value::is_string) => {
            for line in items.iter().filter_map(Value::as_str) {
                println!("{line}");
            }
        }
        Value::Null => println!("The runtime did not report hardware."),
        other => print_json(other),
    }
}

fn human_size(size: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut value = size as f64;
    let mut unit = 0;
    while value >= 1000.0 && unit < UNITS.len() - 1 {
        value /= 1000.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{size} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

fn format_ms(value: Option<f64>) -> String {
    value
        .map(|millis| format!("{millis:.1} ms"))
        .unwrap_or_else(|| "n/a".to_string())
}

fn text_field(value: &Value, field: &str) -> String {
    value
        .get(field)
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string()
}

fn print_json(value: &Value) {
    println!(
        "{}",
        serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
    );
}

#[cfg(test)]
mod tests {
    use super::human_size;

    #[test]
    fn sizes_use_decimal_units() {
        assert_eq!(human_size(0), "0 B");
        assert_eq!(human_size(999), "999 B");
        assert_eq!(human_size(1_000), "1.0 KB");
        assert_eq!(human_size(1_500_000), "1.5 MB");
        assert_eq!(human_size(2_000_000_000), "2.0 GB");
    }
}
