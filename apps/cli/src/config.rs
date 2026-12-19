use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::error::CliError;

pub const DEFAULT_URL: &str = "http://127.0.0.1:8310";

#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Config {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
}

impl Config {
    /// `JXCLOUD_HOME` wins, then `%USERPROFILE%\.jxcloud` (Windows) or `~/.jxcloud`.
    pub fn path() -> Result<PathBuf, CliError> {
        if let Some(home) = std::env::var_os("JXCLOUD_HOME") {
            return Ok(PathBuf::from(home).join("config.json"));
        }
        let user = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
        user.map(|path| PathBuf::from(path).join(".jxcloud").join("config.json"))
            .ok_or_else(|| {
                CliError::Config("cannot locate a home directory; set JXCLOUD_HOME".into())
            })
    }

    pub fn load() -> Result<Config, CliError> {
        let path = Self::path()?;
        if !path.exists() {
            return Ok(Config::default());
        }
        let text = std::fs::read_to_string(&path)?;
        serde_json::from_str(&text).map_err(|error| {
            CliError::Config(format!("{} is not valid JSON: {error}", path.display()))
        })
    }

    pub fn save(&self) -> Result<PathBuf, CliError> {
        let path = Self::path()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(self)
            .map_err(|error| CliError::Config(error.to_string()))?;
        std::fs::write(&path, text)?;
        Ok(path)
    }

    pub fn delete() -> Result<bool, CliError> {
        let path = Self::path()?;
        if path.exists() {
            std::fs::remove_file(&path)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

/// Show only enough of a key to recognize it: `jx_abcd…wxyz`.
pub fn mask_key(key: &str) -> String {
    let chars: Vec<char> = key.chars().collect();
    if chars.len() <= 10 {
        return "****".to_string();
    }
    let head: String = chars[..6].iter().collect();
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("{head}…{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_keys_are_fully_masked() {
        assert_eq!(mask_key(""), "****");
        assert_eq!(mask_key("jx_123456"), "****");
    }

    #[test]
    fn long_keys_keep_only_prefix_and_suffix() {
        let masked = mask_key("jx_abcdefghijklmnop");
        assert_eq!(masked, "jx_abc…mnop");
        assert!(!masked.contains("defghij"));
    }
}
