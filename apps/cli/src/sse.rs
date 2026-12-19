use serde_json::Value;

#[derive(Debug, PartialEq)]
pub enum SseEvent {
    Data(Value),
    Done,
}

/// Parse one SSE line from an OpenAI-compatible stream. Comments, blank
/// lines, `event:` names and unparseable payloads are ignored.
pub fn parse_line(line: &str) -> Option<SseEvent> {
    let line = line.trim_end_matches('\r');
    let payload = line.strip_prefix("data:")?.trim();
    if payload == "[DONE]" {
        return Some(SseEvent::Done);
    }
    if payload.is_empty() {
        return None;
    }
    serde_json::from_str(payload).ok().map(SseEvent::Data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_payloads() {
        let event = parse_line(r#"data: {"choices":[{"delta":{"content":"hi"}}]}"#);
        match event {
            Some(SseEvent::Data(value)) => {
                assert_eq!(value.pointer("/choices/0/delta/content"), Some(&Value::from("hi")))
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }

    #[test]
    fn parses_done() {
        assert_eq!(parse_line("data: [DONE]"), Some(SseEvent::Done));
        assert_eq!(parse_line("data: [DONE]\r"), Some(SseEvent::Done));
    }

    #[test]
    fn ignores_non_data_lines() {
        assert_eq!(parse_line(""), None);
        assert_eq!(parse_line(": keep-alive"), None);
        assert_eq!(parse_line("event: message"), None);
        assert_eq!(parse_line("data: not json"), None);
        assert_eq!(parse_line("data: "), None);
    }
}
