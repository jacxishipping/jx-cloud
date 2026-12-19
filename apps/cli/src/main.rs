use clap::{Parser, Subcommand};
use std::process::ExitCode;

mod bench;
mod client;
mod commands;
mod config;
mod error;
mod sse;

#[derive(Parser, Debug)]
#[command(name = "jxcloud", version, about = "CLI for JX Cloud runtimes")]
pub struct Cli {
    /// Runtime or gateway base URL (overrides the saved config).
    #[arg(long, global = true, env = "JXCLOUD_URL")]
    pub url: Option<String>,
    /// API key (overrides the saved config; never printed).
    #[arg(long, global = true, env = "JXCLOUD_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    /// Print machine-readable JSON.
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Save the endpoint and API key after verifying them.
    Login {
        #[arg(long)]
        url: String,
        #[arg(long)]
        api_key: String,
    },
    /// Delete the saved endpoint and API key.
    Logout,
    /// Show the effective endpoint and a masked API key.
    Config,
    /// Check that the runtime is reachable.
    Health,
    /// List loaded models, or manage the local model store.
    Models {
        #[command(subcommand)]
        action: Option<ModelAction>,
    },
    /// Show detected hardware.
    Hardware,
    /// Show runtime state, engine, model and capabilities.
    Runtime,
    /// Manage runtime sessions.
    Sessions {
        #[command(subcommand)]
        action: SessionAction,
    },
    /// Send one chat message.
    Chat {
        #[arg(long)]
        model: String,
        #[arg(long)]
        message: String,
        /// Stream tokens as they arrive.
        #[arg(long)]
        stream: bool,
        #[arg(long, default_value_t = 256)]
        max_tokens: u32,
    },
    /// Time repeated chat requests against a loaded model.
    Benchmark {
        #[arg(long)]
        model: String,
        #[arg(long, default_value_t = 3)]
        requests: u32,
        #[arg(long, default_value_t = 16)]
        max_tokens: u32,
        #[arg(
            long,
            default_value = "Explain what a KV cache is in one sentence."
        )]
        prompt: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum ModelAction {
    /// Download model weights into the runtime's model store.
    Pull {
        /// Hub repository id (e.g. org/name) or a local path.
        model: String,
        /// Branch, tag or commit to download.
        #[arg(long)]
        revision: Option<String>,
    },
}

#[derive(Subcommand, Debug)]
pub enum SessionAction {
    List,
    Create {
        #[arg(long)]
        model: String,
    },
    Delete {
        #[arg(long)]
        id: String,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_without_a_subcommand_lists() {
        let cli = Cli::try_parse_from(["jxcloud", "models"]).unwrap();
        assert!(matches!(cli.command, Command::Models { action: None }));
    }

    #[test]
    fn models_pull_parses_the_model_and_revision() {
        let cli =
            Cli::try_parse_from(["jxcloud", "models", "pull", "org/name", "--revision", "v1"])
                .unwrap();
        match cli.command {
            Command::Models {
                action: Some(ModelAction::Pull { model, revision }),
            } => {
                assert_eq!(model, "org/name");
                assert_eq!(revision.as_deref(), Some("v1"));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }
}

fn run(cli: Cli) -> Result<(), error::CliError> {
    let config = config::Config::load()?;
    match &cli.command {
        Command::Login { url, api_key } => commands::login(url, api_key),
        Command::Logout => commands::logout(),
        Command::Config => commands::show_config(&config, &cli),
        _ => {
            let url = cli
                .url
                .clone()
                .or_else(|| config.url.clone())
                .unwrap_or_else(|| config::DEFAULT_URL.to_string());
            let api_key = cli.api_key.clone().or_else(|| config.api_key.clone());
            let client = client::RuntimeClient::new(&url, api_key)?;
            commands::execute(&cli, &client)
        }
    }
}
