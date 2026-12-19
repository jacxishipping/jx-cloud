use std::fmt;

/// Errors surfaced to the user. Messages never contain credentials.
#[derive(Debug)]
pub enum CliError {
    Config(String),
    Http(String),
    Api { status: u16, message: String },
    Json(String),
    Io(String),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CliError::Config(message) => write!(f, "configuration: {message}"),
            CliError::Http(message) => write!(f, "request failed: {message}"),
            CliError::Api { status, message } => write!(f, "runtime returned {status}: {message}"),
            CliError::Json(message) => write!(f, "invalid response: {message}"),
            CliError::Io(message) => write!(f, "io: {message}"),
        }
    }
}

impl std::error::Error for CliError {}

impl From<std::io::Error> for CliError {
    fn from(error: std::io::Error) -> Self {
        CliError::Io(error.to_string())
    }
}
