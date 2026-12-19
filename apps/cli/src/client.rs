use reqwest::blocking::{Client, RequestBuilder, Response};
use reqwest::Method;
use serde_json::Value;
use std::time::Duration;

use crate::error::CliError;

/// Blocking HTTP client for the runtime or gateway. The API key is only ever
/// placed in the Authorization header, never in a URL or error message.
pub struct RuntimeClient {
    http: Client,
    base_url: String,
    api_key: Option<String>,
}

impl RuntimeClient {
    pub fn new(base_url: &str, api_key: Option<String>) -> Result<Self, CliError> {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(5))
            // Generation can legitimately take minutes on a large model.
            .timeout(Duration::from_secs(300))
            .build()
            .map_err(|error| CliError::Http(error.to_string()))?;
        Ok(Self {
            http,
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn get(&self, path: &str) -> Result<Value, CliError> {
        self.send(self.request(Method::GET, path))
    }

    pub fn post(&self, path: &str, body: &Value) -> Result<Value, CliError> {
        self.send(self.request(Method::POST, path).json(body))
    }

    pub fn delete(&self, path: &str) -> Result<Value, CliError> {
        self.send(self.request(Method::DELETE, path))
    }

    /// Send a request and hand back the raw response for line-by-line SSE
    /// reading. Errors are still returned as `CliError`.
    pub fn post_stream(&self, path: &str, body: &Value) -> Result<Response, CliError> {
        let response = self
            .request(Method::POST, path)
            .json(body)
            .send()
            .map_err(network_error)?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().unwrap_or_default();
            return Err(api_error(status.as_u16(), &text));
        }
        Ok(response)
    }

    fn request(&self, method: Method, path: &str) -> RequestBuilder {
        let builder = self.http.request(method, join_url(&self.base_url, path));
        match &self.api_key {
            Some(key) => builder.bearer_auth(key),
            None => builder,
        }
    }

    fn send(&self, builder: RequestBuilder) -> Result<Value, CliError> {
        let response = builder.send().map_err(network_error)?;
        let status = response.status();
        let text = response
            .text()
            .map_err(|error| CliError::Http(error.to_string()))?;
        if !status.is_success() {
            return Err(api_error(status.as_u16(), &text));
        }
        if text.trim().is_empty() {
            return Ok(Value::Null);
        }
        serde_json::from_str(&text)
            .map_err(|error| CliError::Json(format!("expected JSON from the runtime: {error}")))
    }
}

pub fn join_url(base: &str, path: &str) -> String {
    format!(
        "{}/{}",
        base.trim_end_matches('/'),
        path.trim_start_matches('/')
    )
}

fn network_error(error: reqwest::Error) -> CliError {
    CliError::Http(error.to_string())
}

/// Prefer the OpenAI-style error message; fall back to a bounded raw body.
fn api_error(status: u16, body: &str) -> CliError {
    let message = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|value| {
            value
                .pointer("/error/message")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| {
            let trimmed = body.trim();
            if trimmed.is_empty() {
                "empty response body".to_string()
            } else {
                trimmed.chars().take(500).collect()
            }
        });
    CliError::Api { status, message }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_join_without_double_slashes() {
        assert_eq!(
            join_url("http://host:8321/", "/v1/models"),
            "http://host:8321/v1/models"
        );
        assert_eq!(
            join_url("http://host:8321", "v1/models"),
            "http://host:8321/v1/models"
        );
    }

    #[test]
    fn api_errors_prefer_the_openai_message() {
        let error = api_error(400, r#"{"error":{"message":"bad model"}}"#);
        assert!(matches!(error, CliError::Api { status: 400, ref message } if message == "bad model"));
    }

    #[test]
    fn api_errors_fall_back_to_a_bounded_body() {
        let body = "x".repeat(2000);
        let error = api_error(500, &body);
        match error {
            CliError::Api { message, .. } => assert_eq!(message.len(), 500),
            other => panic!("unexpected error: {other}"),
        }
    }
}
