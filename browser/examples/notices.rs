//! Attribute only the packages Cargo compiled for the browser artifact.
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::path::PathBuf;
use std::{fs, process::Command};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const CRATES_IO: &str = "registry+https://github.com/rust-lang/crates.io-index";

#[derive(Deserialize)]
struct Metadata {
    packages: Vec<Package>,
    workspace_members: Vec<String>,
}

#[derive(Deserialize)]
struct Package {
    id: String,
    name: String,
    version: String,
    source: Option<String>,
    license: Option<String>,
    license_file: Option<PathBuf>,
    manifest_path: PathBuf,
}

// Workspace metadata may include features enabled only by unrelated packages.
fn dependencies<'a>(metadata: &'a Metadata, build: &[u8]) -> Result<Vec<&'a Package>> {
    let packages: BTreeMap<_, _> = metadata
        .packages
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect();
    let mut found = BTreeMap::new();
    let mut browser = false;
    let mut success = false;
    for item in serde_json::Deserializer::from_slice(build).into_iter::<serde_json::Value>() {
        let message = item?;
        match message["reason"].as_str() {
            Some("compiler-artifact") => {
                let id = message["package_id"].as_str().ok_or("Missing package ID")?;
                let pkg = *packages.get(id).ok_or("Unknown build artifact")?;
                if pkg.name == "forge-browser" && metadata.workspace_members.contains(&pkg.id) {
                    browser = true;
                }
                if pkg.source.is_some() {
                    found.insert(&pkg.id, pkg);
                }
            }
            Some("build-finished") => success = message["success"].as_bool().unwrap_or(false),
            _ => {}
        }
    }
    if !browser || !success || found.is_empty() {
        return Err("Incomplete browser build".into());
    }
    Ok(found.into_values().collect())
}

fn cargo(args: &[&str]) -> Result<Vec<u8>> {
    let executable = PathBuf::from(std::env::var_os("CARGO").ok_or("Run via cargo run")?);
    if !executable.is_absolute() {
        return Err("Expected absolute Cargo path".into());
    }
    let result = Command::new(executable)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(args)
        .output()?;
    if !result.status.success() {
        return Err(String::from_utf8_lossy(&result.stderr).into_owned().into());
    }
    Ok(result.stdout)
}

fn header(pkg: &Package) -> Result<String> {
    let source = match pkg.source.as_deref().ok_or("Missing source")? {
        CRATES_IO => format!("https://crates.io/crates/{}/{}", pkg.name, pkg.version),
        other => other.to_owned(),
    };
    let license = match (&pkg.license, &pkg.license_file) {
        (Some(expression), _) => expression.clone(),
        (None, Some(file)) => format!("see {}", file.display()),
        _ => return Err(format!("Missing license declaration for {}", pkg.name).into()),
    };
    Ok(format!("{} {} ({license}) {source}", pkg.name, pkg.version))
}

fn collect(pkg: &Package, notices: &mut BTreeMap<String, Vec<String>>) -> Result<()> {
    let root = pkg
        .manifest_path
        .parent()
        .ok_or("Missing manifest directory")?
        .canonicalize()?;
    let mut files = BTreeSet::new();
    if let Some(file) = &pkg.license_file {
        files.insert(root.join(file).canonicalize()?);
    }
    for entry in fs::read_dir(&root)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_ascii_uppercase();
        if ["LICENSE", "COPYING", "NOTICE"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
            && entry.file_type()?.is_file()
        {
            files.insert(entry.path().canonicalize()?);
        }
    }
    if files.is_empty() {
        return Err(format!("Missing license for {}", pkg.name).into());
    }
    for file in files {
        let local = file.strip_prefix(&root)?;
        if !file.is_file() {
            return Err("Not a regular license file".into());
        }
        let contents = fs::read_to_string(&file)?;
        let text = contents
            .lines()
            .map(str::trim_end)
            .collect::<Vec<_>>()
            .join("\n");
        if text.trim().is_empty() {
            return Err(format!("Empty license for {}", pkg.name).into());
        }
        notices
            .entry(text.trim().to_owned())
            .or_default()
            .push(format!(
                "{} {} / {}",
                pkg.name,
                pkg.version,
                local.display()
            ));
    }
    Ok(())
}

fn main() -> Result<()> {
    let build = cargo(&[
        "build",
        "--locked",
        "-p",
        "forge-browser",
        "--profile",
        "browser",
        "--target",
        "wasm32-unknown-unknown",
        "--message-format=json",
    ])?;
    let metadata: Metadata = serde_json::from_slice(&cargo(&[
        "metadata",
        "--locked",
        "--format-version",
        "1",
        "--filter-platform",
        "wasm32-unknown-unknown",
    ])?)?;
    let mut output = vec!["Audio Forge browser build · third-party notices\n".to_owned()];
    let mut notices = BTreeMap::new();
    for pkg in dependencies(&metadata, &build)? {
        output.push(header(pkg)?);
        collect(pkg, &mut notices)?;
    }
    for (text, labels) in notices {
        output.push(format!(
            "\n{}\n{}\n\n{text}",
            "=".repeat(72),
            labels.join("\n")
        ));
    }
    println!("{}", output.join("\n"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_browser_dependencies_are_included() {
        let metadata: Metadata = serde_json::from_value(json!({
            "workspace_members":["root","other"],
            "packages":[
                {"id":"root","name":"forge-browser","version":"1","manifest_path":"root/Cargo.toml"},
                {"id":"other","name":"other","version":"1","manifest_path":"other/Cargo.toml"},
                {"id":"lib","name":"lib","version":"2","source":CRATES_IO,"manifest_path":"lib/Cargo.toml"},
                {"id":"unused","name":"unused","version":"1","source":CRATES_IO,"manifest_path":"unused/Cargo.toml"}
            ]
        })).unwrap();
        let build = br#"{"reason":"compiler-artifact","package_id":"lib","fresh":true}
            {"reason":"compiler-artifact","package_id":"lib"}
            {"reason":"compiler-artifact","package_id":"root"}
            {"reason":"build-finished","success":true}"#;
        let found = dependencies(&metadata, build).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "lib");
        assert!(dependencies(&metadata, b"").is_err());
    }

    #[test]
    fn attribution_preserves_source_and_license_file() {
        let mut pkg: Package = serde_json::from_value(json!({
            "id":"lib","name":"example","version":"1","manifest_path":"Cargo.toml",
            "source":CRATES_IO,"license":"MIT"
        }))
        .unwrap();
        assert_eq!(
            header(&pkg).unwrap(),
            "example 1 (MIT) https://crates.io/crates/example/1"
        );
        pkg.license = None;
        assert!(header(&pkg).is_err());
        pkg.license_file = Some("terms.txt".into());
        for source in [
            "git+https://example.org/lib#abc",
            "registry+https://example.org/index",
        ] {
            pkg.source = Some(source.to_owned());
            assert_eq!(
                header(&pkg).unwrap(),
                format!("example 1 (see terms.txt) {source}")
            );
        }
    }
}
