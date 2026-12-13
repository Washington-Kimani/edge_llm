use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, PartialEq)]
enum CliCommand {
    Help,
    Version,
    Run(RunOptions),
}

#[derive(Debug, PartialEq)]
struct RunOptions {
    model: PathBuf,
    server: Option<PathBuf>,
    context_size: u32,
    parallel: u32,
    gpu_layers: String,
    host: String,
    port: u16,
    extra_args: Vec<OsString>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            model: PathBuf::new(),
            server: None,
            context_size: 2048,
            parallel: 1,
            gpu_layers: "auto".to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 8080,
            extra_args: Vec::new(),
        }
    }
}

fn main() -> ExitCode {
    match parse_args(env::args_os().skip(1)) {
        Ok(CliCommand::Help) => {
            print_help();
            ExitCode::SUCCESS
        }
        Ok(CliCommand::Version) => {
            println!("edge-llm {VERSION}");
            ExitCode::SUCCESS
        }
        Ok(CliCommand::Run(options)) => match run(options) {
            Ok(code) => ExitCode::from(code),
            Err(error) => {
                eprintln!("edge-llm: {error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("edge-llm: {error}\n\nRun `edge-llm --help` for usage.");
            ExitCode::FAILURE
        }
    }
}

fn parse_args(args: impl IntoIterator<Item = OsString>) -> Result<CliCommand, String> {
    let mut args = args.into_iter();
    let Some(command) = args.next() else {
        return Ok(CliCommand::Help);
    };

    match command.to_str() {
        Some("--help" | "-h" | "help") => Ok(CliCommand::Help),
        Some("--version" | "-V") => Ok(CliCommand::Version),
        Some("run") => parse_run_options(args),
        Some(other) => Err(format!("unknown command or option `{other}`")),
        None => Err("command must be valid UTF-8".to_owned()),
    }
}

fn parse_run_options(args: impl IntoIterator<Item = OsString>) -> Result<CliCommand, String> {
    let mut options = RunOptions::default();
    let mut args = args.into_iter();

    while let Some(argument) = args.next() {
        if argument == OsStr::new("--") {
            options.extra_args.extend(args);
            break;
        }

        let argument = argument
            .to_str()
            .ok_or_else(|| "options must be valid UTF-8".to_owned())?;
        match argument {
            "--help" | "-h" => return Ok(CliCommand::Help),
            "--model" | "-m" => {
                options.model = PathBuf::from(required_os_value(&mut args, argument)?);
            }
            "--server" => {
                options.server = Some(PathBuf::from(required_os_value(&mut args, argument)?));
            }
            "--ctx-size" => {
                options.context_size =
                    parse_positive(required_value(&mut args, argument)?, argument)?;
            }
            "--parallel" => {
                options.parallel = parse_positive(required_value(&mut args, argument)?, argument)?;
            }
            "--n-gpu-layers" => {
                let value = required_value(&mut args, argument)?;
                if value != "auto" && value != "all" {
                    value
                        .parse::<u32>()
                        .map_err(|_| format!("`{argument}` must be `auto`, `all`, or a number"))?;
                }
                options.gpu_layers = value;
            }
            "--host" => options.host = required_value(&mut args, argument)?,
            "--port" => {
                options.port = required_value(&mut args, argument)?
                    .parse::<u16>()
                    .ok()
                    .filter(|port| *port != 0)
                    .ok_or_else(|| "`--port` must be between 1 and 65535".to_owned())?;
            }
            other => return Err(format!("unknown option `{other}`")),
        }
    }

    if options.model.as_os_str().is_empty() {
        return Err("a model file is required; pass it with `--model PATH`".to_owned());
    }

    Ok(CliCommand::Run(options))
}

fn required_value(
    args: &mut impl Iterator<Item = OsString>,
    option: &str,
) -> Result<String, String> {
    required_os_value(args, option)?
        .into_string()
        .map_err(|_| format!("`{option}` value must be valid UTF-8"))
}

fn required_os_value(
    args: &mut impl Iterator<Item = OsString>,
    option: &str,
) -> Result<OsString, String> {
    args.next()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("`{option}` requires a value"))
}

fn parse_positive(value: String, option: &str) -> Result<u32, String> {
    value
        .parse::<u32>()
        .ok()
        .filter(|number| *number > 0)
        .ok_or_else(|| format!("`{option}` must be a positive integer"))
}

fn run(options: RunOptions) -> Result<u8, String> {
    let metadata = fs::metadata(&options.model).map_err(|error| {
        format!(
            "cannot read model file `{}`: {error}",
            options.model.display()
        )
    })?;
    if !metadata.is_file() {
        return Err(format!(
            "model path `{}` is not a file",
            options.model.display()
        ));
    }

    let server = resolve_server(options.server.as_deref())?;
    let endpoint = format!("http://{}:{}/", options.host, options.port);

    println!("Starting local model server at {endpoint}");
    println!("Model: {}", options.model.display());
    println!("Press Ctrl+C to stop the server.");

    let status = make_server_command(&server, &options)
        .status()
        .map_err(|error| {
            format!(
                "failed to start llama.cpp server `{}`: {error}",
                server.path.display()
            )
        })?;

    Ok(status.code().unwrap_or(1).clamp(0, 255) as u8)
}

fn make_server_command(server: &ResolvedServer, options: &RunOptions) -> Command {
    let mut command = Command::new(&server.path);
    if server.use_server_subcommand {
        command.arg("server");
    }
    command
        .arg("--model")
        .arg(&options.model)
        .arg("--ctx-size")
        .arg(options.context_size.to_string())
        .arg("--parallel")
        .arg(options.parallel.to_string())
        .arg("--n-gpu-layers")
        .arg(&options.gpu_layers)
        .arg("--host")
        .arg(&options.host)
        .arg("--port")
        .arg(options.port.to_string())
        .arg("--fit")
        .arg("on")
        .args(&options.extra_args);
    command
}

struct ResolvedServer {
    path: PathBuf,
    use_server_subcommand: bool,
}

fn resolve_server(explicit: Option<&Path>) -> Result<ResolvedServer, String> {
    let candidates: Vec<(&OsStr, bool)> = match explicit {
        Some(path) => vec![(path.as_os_str(), is_llama_cli(path))],
        None => vec![
            (OsStr::new("llama-server"), false),
            (OsStr::new("llama"), true),
        ],
    };

    for (candidate, use_server_subcommand) in candidates {
        if let Some(path) = find_executable(candidate) {
            return Ok(ResolvedServer {
                path,
                use_server_subcommand,
            });
        }
    }

    Err(
        "could not find `llama-server` or `llama` on PATH; install a recent llama.cpp build or pass `--server PATH`"
            .to_owned(),
    )
}

fn is_llama_cli(path: &Path) -> bool {
    path.file_name()
        .and_then(OsStr::to_str)
        .map(|name| name.eq_ignore_ascii_case("llama") || name.eq_ignore_ascii_case("llama.exe"))
        .unwrap_or(false)
}

fn find_executable(candidate: &OsStr) -> Option<PathBuf> {
    let candidate_path = Path::new(candidate);
    if candidate_path.components().count() > 1 || candidate_path.is_absolute() {
        return is_executable(candidate_path).then(|| candidate_path.to_path_buf());
    }

    let path = env::var_os("PATH")?;
    for directory in env::split_paths(&path) {
        let executable = directory.join(candidate);
        if is_executable(&executable) {
            return Some(executable);
        }

        #[cfg(windows)]
        if executable.extension().is_none() {
            let with_extension = executable.with_extension("exe");
            if is_executable(&with_extension) {
                return Some(with_extension);
            }
        }
    }
    None
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    fs::metadata(path)
        .map(|metadata| metadata.is_file() && metadata.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

#[cfg(windows)]
fn is_executable(path: &Path) -> bool {
    fs::metadata(path)
        .map(|metadata| metadata.is_file())
        .unwrap_or(false)
}

#[cfg(not(any(unix, windows)))]
fn is_executable(path: &Path) -> bool {
    fs::metadata(path)
        .map(|metadata| metadata.is_file())
        .unwrap_or(false)
}

fn print_help() {
    println!(
        "edge-llm {VERSION}\n\
         Launch llama.cpp's local web server with conservative edge-device defaults.\n\n\
         USAGE:\n\
         \x20 edge-llm run --model <FILE> [OPTIONS] [-- <LLAMA.CPP OPTIONS>...]\n\n\
         OPTIONS:\n\
         \x20 -m, --model <FILE>       Local GGUF model file (required)\n\
         \x20     --server <PATH>      llama-server or the unified llama executable\n\
         \x20     --ctx-size <TOKENS>  Context size (default: 2048)\n\
         \x20     --parallel <N>       Parallel slots (default: 1)\n\
         \x20     --n-gpu-layers <N>   GPU layers: auto, all, or a number (default: auto)\n\
         \x20     --host <ADDRESS>     Bind address (default: 127.0.0.1)\n\
         \x20     --port <PORT>        HTTP port (default: 8080)\n\
         \x20 -h, --help              Show this help\n\
         \x20     --version            Show version\n\n\
         The llama.cpp web UI is served at http://127.0.0.1:8080/ by default.\n\
         Options after `--` are passed through to llama.cpp."
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os_args(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    #[test]
    fn run_uses_edge_safe_defaults() {
        let parsed = parse_args(os_args(&["run", "--model", "model.gguf"])).unwrap();
        let CliCommand::Run(options) = parsed else {
            panic!("expected run command");
        };

        assert_eq!(options.context_size, 2048);
        assert_eq!(options.parallel, 1);
        assert_eq!(options.gpu_layers, "auto");
        assert_eq!(options.host, "127.0.0.1");
        assert_eq!(options.port, 8080);
    }

    #[test]
    fn run_preserves_explicit_options_and_backend_arguments() {
        let parsed = parse_args(os_args(&[
            "run",
            "-m",
            "model.gguf",
            "--ctx-size",
            "4096",
            "--parallel",
            "2",
            "--n-gpu-layers",
            "all",
            "--",
            "--jinja",
        ]))
        .unwrap();
        let CliCommand::Run(options) = parsed else {
            panic!("expected run command");
        };

        assert_eq!(options.context_size, 4096);
        assert_eq!(options.parallel, 2);
        assert_eq!(options.gpu_layers, "all");
        assert_eq!(options.extra_args, os_args(&["--jinja"]));
    }

    #[test]
    fn run_rejects_missing_model_and_invalid_context() {
        assert!(parse_args(os_args(&["run"])).is_err());
        assert!(
            parse_args(os_args(&[
                "run",
                "--model",
                "model.gguf",
                "--ctx-size",
                "0"
            ]))
            .is_err()
        );
    }

    #[test]
    fn unified_llama_binary_is_recognized() {
        assert!(is_llama_cli(Path::new("llama")));
        assert!(is_llama_cli(Path::new("llama.exe")));
        assert!(!is_llama_cli(Path::new("llama-server")));
    }

    #[test]
    fn command_uses_local_server_defaults_and_passes_through_extras() {
        let options = RunOptions {
            model: PathBuf::from("model.gguf"),
            extra_args: os_args(&["--jinja"]),
            ..RunOptions::default()
        };
        let server = ResolvedServer {
            path: PathBuf::from("llama"),
            use_server_subcommand: true,
        };
        let command = make_server_command(&server, &options);
        let arguments: Vec<String> = command
            .get_args()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect();

        assert_eq!(
            arguments,
            [
                "server",
                "--model",
                "model.gguf",
                "--ctx-size",
                "2048",
                "--parallel",
                "1",
                "--n-gpu-layers",
                "auto",
                "--host",
                "127.0.0.1",
                "--port",
                "8080",
                "--fit",
                "on",
                "--jinja",
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn model_path_can_contain_non_utf8_bytes() {
        use std::os::unix::ffi::OsStringExt;

        let model_path = OsString::from_vec(vec![b'm', 0xff]);
        let parsed = parse_args(vec![
            OsString::from("run"),
            OsString::from("--model"),
            model_path.clone(),
        ])
        .unwrap();
        let CliCommand::Run(options) = parsed else {
            panic!("expected run command");
        };

        assert_eq!(options.model.as_os_str(), model_path);
    }
}
