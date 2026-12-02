"""Install DataHub's stdio server in coding clients without extra dependencies."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import lru_cache
from itertools import pairwise
from pathlib import Path


@dataclass(frozen=True)
class ClientAdapter:
    key: str
    binary: str | None
    section: str
    user_paths: tuple[Path, ...]
    project_paths: tuple[Path, ...]
    indicators: tuple[Path, ...] = ()

    def path(self, scope: str) -> Path | None:
        candidates = self.user_paths if scope == "user" else self.project_paths
        return _existing_first(candidates)

    def detected(self, *, project: bool = True) -> bool:
        return bool(
            self.binary and shutil.which(self.binary)
            or any(path.exists() for path in (*self.user_paths, *self.indicators))
            or project and any(path.exists() for path in self.project_paths)
        )

    def entry(self, command: list[str], *, section: str | None = None) -> dict:
        if self.key == "opencode":
            activation = {"disabled": False} if section == "mcp.servers" else {"enabled": True}
            return {"type": "local", "command": command, **activation}
        result = {"command": command[0], "args": command[1:]}
        if self.key == "grok":
            result["enabled"] = True
        if self.key in {"claude-code", "vscode"}:
            result["type"] = "stdio"
        return result


def _existing_first(paths: tuple[Path, ...]) -> Path | None:
    return next((path for path in paths if path.exists() or path.is_symlink()), paths[0] if paths else None)


def _environment_path(key: str, default: Path) -> Path:
    return Path(os.getenv(key) or default).expanduser().absolute()


def _project_root() -> Path:
    try:
        process = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True, timeout=3
        )
        return Path(process.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return Path.cwd()


def clients(project: Path) -> tuple[ClientAdapter, ...]:
    home = Path.home()
    system = platform.system()
    xdg = _environment_path("XDG_CONFIG_HOME", home / ".config")
    appdata = _environment_path("APPDATA", home / "AppData/Roaming")
    local = _environment_path("LOCALAPPDATA", home / "AppData/Local")
    if system == "Darwin":
        user_apps = home / "Library/Application Support"
        application_roots = (Path("/Applications"), home / "Applications")
    elif system == "Windows":
        user_apps = appdata
        application_roots = (local / "Programs", Path(os.getenv("ProgramFiles", "C:/Program Files")))
    else:
        user_apps = xdg
        application_roots = (Path("/usr/share/applications"), home / ".local/share/applications")

    def applications(mac: str, windows: str, linux: str) -> tuple[Path, ...]:
        name = {"Darwin": mac, "Windows": windows}.get(system, linux)
        return tuple(root / name for root in application_roots)

    claude = _environment_path("CLAUDE_CONFIG_DIR", home / ".claude")
    claude_config = claude / ".claude.json" if os.getenv("CLAUDE_CONFIG_DIR") else home / ".claude.json"
    codex = _environment_path("CODEX_HOME", home / ".codex")
    grok = _environment_path("GROK_HOME", home / ".grok")
    opencode = xdg / "opencode"
    gemini = home / ".gemini"
    cursor = home / ".cursor"
    windsurf = home / ".codeium/windsurf"
    desktop = user_apps / "Claude"
    code = user_apps / "Code/User"
    editor_windsurf = user_apps / "Windsurf"
    windsurf_paths = (windsurf / "mcp_config.json", windsurf / "mcp.json",
                      editor_windsurf / "mcp_config.json", editor_windsurf / "mcp.json")
    if system == "Windows" and editor_windsurf.is_dir() and not windsurf.is_dir():
        windsurf_paths = windsurf_paths[2:] + windsurf_paths[:2]
    opencode_paths = (opencode / "opencode.json", opencode / "opencode.jsonc", opencode / "config.toml")
    project_opencode = (project / "opencode.json", project / "opencode.jsonc", project / ".opencode/config.toml")
    if os.getenv("OPENCODE_CONFIG"):
        opencode_paths = (_environment_path("OPENCODE_CONFIG", opencode_paths[0]), *opencode_paths)
    return (
        ClientAdapter("claude-code", "claude", "mcpServers", (claude_config,), (project / ".mcp.json",), (claude,)),
        ClientAdapter("codex", "codex", "mcp_servers", (codex / "config.toml",), (project / ".codex/config.toml",), (codex,)),
        ClientAdapter("grok", "grok", "mcp_servers", (grok / "config.toml",), (project / ".grok/config.toml",), (grok,)),
        ClientAdapter("opencode", "opencode", "mcp", opencode_paths, project_opencode, (opencode,)),
        ClientAdapter("gemini", "gemini", "mcpServers", (gemini / "settings.json",),
                      (project / ".gemini/settings.json",), (gemini,)),
        ClientAdapter("cursor", "cursor", "mcpServers", (cursor / "mcp.json",), (project / ".cursor/mcp.json",),
                      (cursor, *applications("Cursor.app", "cursor", "cursor.desktop"))),
        ClientAdapter("windsurf", "windsurf", "mcpServers", windsurf_paths, (),
                      (windsurf, editor_windsurf, *applications("Windsurf.app", "Windsurf", "windsurf.desktop"))),
        ClientAdapter("claude-desktop", None, "mcpServers", (desktop / "claude_desktop_config.json",), (),
                      (desktop, *applications("Claude.app", "Claude", "claude.desktop"))),
        ClientAdapter("vscode", "code", "servers", (code / "mcp.json",), (project / ".vscode/mcp.json",),
                      (code, project / ".vscode", *applications("Visual Studio Code.app", "Microsoft VS Code", "code.desktop"))),
    )


def server_command(use_uvx: bool = False) -> list[str]:
    if use_uvx:
        found = shutil.which("uvx")
        return [str(Path(found).absolute()) if found else "uvx", "--from", "datahub-cli", "dhub", "mcp"]
    found = shutil.which("dhub")
    if found:
        return [str(Path(found).absolute()), "mcp"]
    sibling = Path(sys.executable).with_name("dhub.exe" if os.name == "nt" else "dhub")
    if sibling.is_file():
        return [str(sibling.absolute()), "mcp"]
    return [str(Path(sys.executable).absolute()), "-m", "datahub", "mcp"]


def _server_name(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]{0,63}", value):
        raise argparse.ArgumentTypeError("Use 1–64 letters, numbers, underscores, or hyphens, starting without a hyphen")
    return value


# JSONC comments and trailing commas are replaced with spaces so token offsets
# still refer to the original source. Strings are kept verbatim.
_JSONC = re.compile(r'("(?:[^"\\]|\\.)*")|//[^\r\n]*|/\*[\s\S]*?\*/')
_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
_DECODER = json.JSONDecoder()


def _jsonc(text: str) -> str:
    clean = _JSONC.sub(lambda m: m[0] if m[1] else re.sub(r"[^\r\n]", " ", m[0]), text)
    tokens = re.compile(_JSON_STRING.pattern + r"|,(?=\s*[}\]])")
    return tokens.sub(lambda m: " " if m[0] == "," else m[0], clean)


@dataclass(frozen=True)
class Member:
    start: int
    value: int
    end: int
    comma: int | None


def _spaces(text: str, offset: int) -> int:
    while offset < len(text) and text[offset].isspace():
        offset += 1
    return offset


def _members(clean: str, start: int) -> dict[str, Member]:
    cursor = _spaces(clean, start + 1)
    members = {}
    while clean[cursor] != "}":
        key, key_end = _DECODER.raw_decode(clean, cursor)
        value = _spaces(clean, _spaces(clean, key_end) + 1)
        _, end = _DECODER.raw_decode(clean, value)
        next_token = _spaces(clean, end)
        comma = next_token if clean[next_token] == "," else None
        members[key] = Member(cursor, value, end, comma)
        cursor = _spaces(clean, comma + 1) if comma is not None else next_token
    return members


def _format_json(value, indent: int = 0) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).replace("\n", "\n" + " " * indent)


def _jsonc_patch(text: str, section: str, name: str, entry: dict | None) -> str:
    clean = _jsonc(text)
    start = _spaces(clean, 0)
    members = _members(clean, start)
    depth = 0
    path = section.split(".")
    while depth < len(path) and path[depth] in members:
        start = members[path[depth]].value
        members = _members(clean, start)
        depth += 1
    key, value = name, entry
    if depth < len(path):
        key, value = path[depth], {name: entry}
        for component in reversed(path[depth + 1:]):
            value = {component: value}
    if member := members.get(key):
        if entry is not None:
            indent = member.start - (text.rfind("\n", 0, member.start) + 1)
            return text[:member.value] + _format_json(value, indent) + text[member.end:]
        # JSONC's trailing comma was removed from the sanitized string.
        end = member.end
        comma = member.comma
        if comma is None:
            raw_token = _spaces_after_comments(text, end)
            comma = raw_token if text[raw_token:raw_token + 1] == "," else None
        if comma is not None:
            return text[:member.start] + text[end:comma] + text[comma + 1:]
        previous = next((item.comma for item in reversed(tuple(members.values())) if item.end < member.start), None)
        if previous is not None:
            return text[:previous] + text[previous + 1:member.start] + text[end:]
        return text[:member.start] + text[end:]
    if entry is None:
        return text
    indent = 2 * (depth + 1)
    field = " " * indent + json.dumps(key) + ": " + _format_json(value, indent)
    tail = text[start + 1:]
    if not tail.startswith(("\n", "\r")):
        tail = "\n" + " " * (indent - 2) + tail
    return text[:start + 1] + "\n" + field + ("," if members else "") + tail


def _spaces_after_comments(text: str, start: int) -> int:
    while True:
        start = _spaces(text, start)
        comment = _JSONC.match(text, start)
        if not comment or comment[1]:
            return start
        start = comment.end()


_TOML_TOKEN = re.compile(
    r"""(?P<comment>#[^\r\n]*)|(?P<multi>"{3}|'{3})|"(?:[^"\\]|\\.)*"|'[^']*'|(?P<group>[\[\]{}])"""
)


def _toml_section(header: str) -> tuple[str, ...]:
    try:
        obj = tomllib.loads(header + "\n")
    except tomllib.TOMLDecodeError:
        return ()
    names = []
    while isinstance(obj, dict) and len(obj) == 1:
        key, obj = next(iter(obj.items()))
        names.append(key)
        if isinstance(obj, list):
            obj = obj[0]
    return tuple(names) if obj == {} else ()


def _toml_headers(lines: list[str]) -> list[tuple[int, tuple[str, ...]]]:
    multiline = ""
    headers = []
    nesting = 0
    for index, line in enumerate(lines):
        if not multiline and not nesting and line.lstrip().startswith("[") and (names := _toml_section(line.strip())):
            headers.append((index, names))
            continue
        offset = 0
        while offset < len(line):
            if multiline:
                end = line.find(multiline, offset)
                if end == -1:
                    break
                if multiline == '"""':
                    slash = end
                    while slash > 0 and line[slash - 1] == "\\":
                        slash -= 1
                    if (end - slash) % 2:
                        offset = end + 1
                        continue
                offset = end + 3
                multiline = ""
            else:
                token = _TOML_TOKEN.search(line, offset)
                if not token or token["comment"]:
                    break
                multiline = token["multi"] or ""
                if token["group"] is not None:
                    nesting += 1 if token["group"] in "[{" else -1
                offset = token.end()
    return headers


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _invalid_constant(value: str):
    raise ValueError(f"Invalid JSON constant: {value}")


def _load_json(text: str):
    return json.loads(text, object_pairs_hook=_json_object, parse_constant=_invalid_constant)


def patch_toml(text: str, section: str, name: str, entry: dict | None) -> str:
    original = tomllib.loads(text)
    lines = text.splitlines(keepends=True)
    target = (section, name)
    headers = _toml_headers(lines) + [(len(lines), ())]
    removed = set()
    for (start, path), (end, _) in pairwise(headers):
        if path[:2] != target:
            continue
        # Keep blank lines and leading comments for the neighboring section.
        while end > start + 1 and (not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")):
            end -= 1
        removed.update(range(start, end))
    result = "".join(line for index, line in enumerate(lines) if index not in removed)
    if entry is not None:
        result = result.rstrip("\r\n") + ("\n\n" if result.strip() else "")
        result += f"[{section}.{name}]\n"
        for key, value in entry.items():
            result += f"{key} = {json.dumps(value, ensure_ascii=False)}\n"
    try:
        updated = tomllib.loads(result)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"Unable to patch TOML table {section}.{name}: {error}") from error
    servers = original.get(section, {})
    if not isinstance(servers, dict):
        raise ValueError(f"Invalid TOML table at {section}")  # noqa: TRY004 - this is invalid file content.
    servers.pop(name, None)
    if entry is not None:
        original.setdefault(section, {})[name] = entry
    for contents in (original, updated):
        if contents.get(section) == {}:
            contents.pop(section, None)
    if updated != original:
        raise ValueError(f"Unable to isolate {section}.{name}. Use a dedicated TOML table for this server.")
    return result


@dataclass(frozen=True)
class Document:
    text: str
    parsed: dict
    exists: bool
    jsonc: bool
    original: bytes | None
    path: Path

    @classmethod
    def read(cls, path: Path, adapter: ClientAdapter) -> Document:
        try:
            original = path.read_bytes()
        except FileNotFoundError:
            if path.is_symlink():
                raise ValueError("Config is a dangling symlink") from None
            return cls("", {}, False, False, None, path)
        text = original.decode("utf-8-sig")
        jsonc = path.suffix.lower() == ".jsonc"
        if path.suffix.lower() == ".toml":
            parsed = tomllib.loads(text)
        else:
            try:
                parsed = _load_json(_jsonc(text) if jsonc else text)
            except json.JSONDecodeError:
                if adapter.key != "vscode" or jsonc:
                    raise
                parsed, jsonc = _load_json(_jsonc(text)), True
        if not isinstance(parsed, dict) or not isinstance(parsed.get(adapter.section, {}), dict):
            raise ValueError(f"Config and its {adapter.section} field must be objects")  # noqa: TRY004 - invalid file content.
        return cls(text, parsed, True, jsonc, original, path)

    def update(self, section: str, name: str, entry: dict | None) -> str:
        if self.path.suffix.lower() == ".toml":
            return patch_toml(self.text, section, name, entry)
        expected = deepcopy(self.parsed)
        items = _section_entries(expected, section, create=True)
        if entry is None:
            items.pop(name, None)
        else:
            items[name] = entry
        if self.jsonc:
            result = _jsonc_patch(self.text, section, name, entry)
            if _load_json(_jsonc(result)) != expected:
                raise ValueError(f"Unable to isolate {section}.{name} in JSONC")
            return result if result.endswith("\n") else result + "\n"
        return _format_json(expected) + "\n"


def _backup(path: Path, original: bytes) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    backup = path.with_name(f"{path.name}.{stamp}.bak")
    descriptor = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(original)
        stream.flush()
        os.fsync(stream.fileno())
    return backup


def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def write_config(document: Document, content: str) -> Path | None:
    path = document.path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if _read_bytes(path) != document.original:
        raise ValueError("Config changed while it was being edited. Run the command again.")
    mode = stat.S_IMODE(path.stat().st_mode) if document.exists else 0o600
    backup = None
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            prefix = b"\xef\xbb\xbf" if document.original and document.original.startswith(b"\xef\xbb\xbf") else b""
            stream.write(prefix + content.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.chmod(mode)
        if _read_bytes(path) != document.original:
            raise ValueError("Config changed while it was being edited. Run the command again.")
        if document.original is not None:
            backup = _backup(path, document.original)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return backup


@dataclass
class Result:
    client: str
    detected: bool
    configured: bool
    scope: str
    path: str | None
    command: list[str] | None = None
    action: str = "status"
    error: str | None = None
    backup: str | None = None
    native_command: list[str] | None = None
    setting: str | None = None
    entry: dict | None = None


def _entry_command(entry) -> list[str] | None:
    if not isinstance(entry, dict):
        return None
    command = entry.get("command")
    if isinstance(command, list) and all(isinstance(part, str) for part in command):
        return command
    args = entry.get("args", [])
    if isinstance(command, str) and isinstance(args, list) and all(isinstance(arg, str) for arg in args):
        return [command, *args]
    return None


def _result(adapter: ClientAdapter, scope: str) -> Result:
    path = adapter.path(scope)
    return Result(adapter.key, adapter.detected(), False, scope, str(path) if path is not None else None)


def _section_entries(parsed: dict, section: str, *, create: bool = False) -> dict:
    for key in section.split("."):
        parsed = parsed.setdefault(key, {}) if create else parsed.get(key, {})
        if not isinstance(parsed, dict):
            raise ValueError(f"{section} must be an object")  # noqa: TRY004 - invalid config values are reported by the CLI.
    return parsed


@lru_cache(maxsize=8)
def _opencode_uses_nested_config(binary: str) -> bool:
    try:
        result = subprocess.run([binary, "--version"], capture_output=True, text=True, check=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return False
    match = re.search(r"(?:^|\s)v?(\d+)\.", result.stdout)
    return bool(match and int(match[1]) >= 2)


def _client_section(adapter: ClientAdapter, document: Document) -> str:
    if adapter.key == "opencode" and document.path.suffix.lower() != ".toml":
        servers = document.parsed.get("mcp", {}).get("servers")
        if isinstance(servers, dict) and "type" not in servers:
            return "mcp.servers"
        if (binary := shutil.which("opencode")) and _opencode_uses_nested_config(binary):
            return "mcp.servers"
    return adapter.section


def inspect_client(adapter: ClientAdapter, scope: str, name: str) -> Result:
    result = _result(adapter, scope)
    if result.path is None:
        result.action = "unsupported"
        return result
    try:
        document = Document.read(Path(result.path), adapter)
        entry = _section_entries(document.parsed, _client_section(adapter, document)).get(name)
        result.configured = isinstance(entry, dict) and entry.get("disabled") is not True and entry.get("enabled") is not False
        result.command = _entry_command(entry)
    except (OSError, ValueError) as error:
        result.action, result.error = "error", f"Cannot read config: {error}"
    return result


def _matches(current, desired: dict) -> bool:
    if not isinstance(current, dict) or _entry_command(current) != _entry_command(desired):
        return False
    if current.get("enabled") is False:
        return False
    return all(current.get(key, False if key == "disabled" else None) == value
               for key, value in desired.items() if key not in {"command", "args"})


def _native_command(adapter: ClientAdapter, scope: str, name: str, command: list[str], *,
                    removing: bool, document: Document) -> list[str] | None:
    if (adapter.key not in {"claude-code", "codex"} or adapter.key == "codex" and scope != "user"
            or document.path.is_symlink()):
        return None
    # Native CLIs may reformat or add unrelated settings. Use them for a fresh
    # file, or when removing the sole server from a dedicated file.
    if removing:
        if set(document.parsed) != {adapter.section}:
            return None
        if set(document.parsed[adapter.section]) != {name}:
            return None
        if adapter.key == "codex" and "#" in document.text:
            return None
    elif document.exists:
        return None
    binary = shutil.which(adapter.binary) if adapter.binary else None
    if not binary:
        return None
    argv = [binary, "mcp", "remove" if removing else "add"]
    if adapter.key == "claude-code":
        argv += ["--scope", scope]
    argv.append(name)
    if not removing:
        argv += ["--", *command]
    return argv


def _run_native(command: list[str], project: Path, document: Document, adapter: ClientAdapter,
                name: str, desired: dict | None, result: Result) -> bool:
    path = document.path
    if _read_bytes(path) != document.original:
        raise ValueError("Config changed while it was being edited. Run the command again.")
    if document.original is not None:
        result.backup = str(_backup(path.resolve(), document.original))
    try:
        run = subprocess.run(command, cwd=project, capture_output=True, check=False, timeout=20)
        code = run.returncode
    except (OSError, subprocess.SubprocessError):
        code = -1
    updated = Document.read(path, adapter)
    entries = updated.parsed.get(adapter.section, {})
    if desired is None and name not in entries or desired is not None and _matches(entries.get(name), desired):
        return True
    if updated.original != document.original:
        raise ValueError(f"Native MCP command changed the config but could not verify the entry (exit {code})")
    result.native_command = None
    return False


def modify_client(adapter: ClientAdapter, project: Path, scope: str, name: str, command: list[str],
                  *, removing: bool = False, dry_run: bool = False) -> Result:
    result = _result(adapter, scope)
    if result.path is None:
        result.action = "unsupported"
        result.error = f"{adapter.key} supports user scope only"
        return result
    path = Path(result.path)
    try:
        document = Document.read(path, adapter)
        section = _client_section(adapter, document)
        result.setting = f"{section}.{name}"
        servers = _section_entries(document.parsed, section)
        current = servers.get(name)
        result.configured = name in servers
        result.command = _entry_command(current)
        desired = None if removing else adapter.entry(command, section=section)
        if removing and not result.configured:
            result.action = "absent"
            return result
        if desired is not None and _matches(current, desired):
            result.action = "unchanged"
            return result
        content = document.update(section, name, desired)
        result.native_command = _native_command(adapter, scope, name, command, removing=removing, document=document)
        result.entry = desired
        if dry_run:
            result.action = "would-remove" if removing else "would-install"
            return result
        native = result.native_command
        if not native or not _run_native(native, project, document, adapter, name, desired, result):
            backup = write_config(document, content)
            if backup is not None:
                result.backup = str(backup)
        result.action = "removed" if removing else "installed"
        result.configured = not removing
        result.command = None if removing else command
    except (OSError, ValueError) as error:
        result.action, result.error = "error", str(error)
    return result


def _format_command(command: list[str]) -> str:
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


def print_status(results: list[Result], *, stream=None) -> None:
    stream = stream or sys.stdout
    print(f"{'Client':<16} {'Detected':<9} {'Configured':<11} {'Scope / Path':<15} Command", file=stream)
    for result in results:
        detected = "yes" if result.detected else "no"
        configured = "error" if result.error else "yes" if result.configured else "no"
        command = _format_command(result.command) if result.command else "-"
        print(f"{result.client:<16} {detected:<9} {configured:<11} "
              f"{result.scope} / {result.path or 'unsupported'}  |  {command}", file=stream)
        if result.error:
            print(f"  {result.error}", file=stream)


def _print_results(results: list[Result], as_json: bool) -> None:
    if as_json:
        print(json.dumps([asdict(result) for result in results], indent=2))
        return
    if not results:
        print("No supported MCP clients detected.")
    for result in results:
        print(f"{result.client} [{result.action}] {result.path or result.scope}")
        if result.action.startswith("would-"):
            if result.native_command:
                print(f"  {_format_command(result.native_command)}")
            else:
                print(f"  {'Set' if result.entry else 'Remove'} {result.setting}")
                if result.entry:
                    print("  " + json.dumps(result.entry, ensure_ascii=False))
        if result.backup:
            print(f"  Backup {result.backup}")
        if result.error:
            print(f"  {result.error}", file=sys.stderr)


def _copy(text: str) -> None:
    commands = {"Darwin": [("pbcopy",)], "Windows": [("clip",)], "Linux": [
        ("wl-copy",), ("xclip", "-selection", "clipboard")
    ]}
    installed = False
    for cmd in commands.get(platform.system(), commands["Linux"]):
        binary = shutil.which(cmd[0])
        if binary:
            installed = True
            try:
                subprocess.run([binary, *cmd[1:]], input=text, text=True, check=True, timeout=5,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except (OSError, subprocess.SubprocessError):
                continue
    raise ValueError("Unable to copy the JSON to the clipboard" if installed else "No supported clipboard tool found")


def copy_text(text: str) -> None:
    _copy(text)


def server_snippet(name: str = "datahub", *, use_uvx: bool = False) -> str:
    command = server_command(use_uvx)
    return _format_json({"mcpServers": {name: {"command": command[0], "args": command[1:]}}}) + "\n"


def user_client_status() -> list[Result]:
    return [inspect_client(adapter, "user", "datahub") for adapter in clients(_project_root())]


def install_detected(*, use_uvx: bool = False) -> list[Result]:
    project = _project_root()
    command = server_command(use_uvx)
    return [modify_client(adapter, project, "user", "datahub", command)
            for adapter in clients(project) if adapter.detected()]


def configure(args: argparse.Namespace) -> None:
    name = args.name
    if args.mcp_command == "json":
        text = server_snippet(name, use_uvx=args.use_uvx)
        print(text, end="")
        if args.copy:
            _copy(text)
        return
    project = _project_root()
    adapters = clients(project)
    if args.mcp_command == "status":
        results = []
        for adapter in adapters:
            if args.scope:
                results.append(inspect_client(adapter, args.scope, name))
            else:
                results.append(inspect_client(adapter, "user", name))
                path = adapter.path("project")
                if path is not None and (path.exists() or path.is_symlink()):
                    results.append(inspect_client(adapter, "project", name))
        if args.json:
            _print_results(results, True)
        else:
            print_status(results)
        if any(result.error for result in results):
            raise SystemExit(1)
        return
    if args.all and args.clients:
        raise ValueError("Choose --all or specific client names")
    selection = ([adapter for adapter in adapters if adapter.detected()] if not args.clients else
                 [adapter for adapter in adapters if adapter.key in args.clients])
    if selection and not args.clients and not args.all and not args.dry_run and sys.stdin.isatty():
        checks = [inspect_client(adapter, args.scope, name) for adapter in selection]
        print_status(checks, stream=sys.stderr)
        print(f"{args.mcp_command.capitalize()} {name} for the detected clients? [Y/n] ", end="", file=sys.stderr, flush=True)
        try:
            answer = input().strip().lower()
        except EOFError:
            answer = "n"
        if answer not in {"", "y", "yes"}:
            _print_results([], True) if args.json else print("Cancelled.")
            return
    removing = args.mcp_command == "uninstall"
    command = [] if removing else server_command(args.use_uvx)
    results = [modify_client(adapter, project, args.scope, name, command,
                             removing=removing, dry_run=args.dry_run) for adapter in selection]
    _print_results(results, args.json)
    if any(result.action == "error" or args.clients and result.action == "unsupported" for result in results):
        raise SystemExit(1)


def add_commands(parser: argparse.ArgumentParser) -> None:
    subs = parser.add_subparsers(dest="mcp_command")
    serve = subs.add_parser("serve", help="Run the stdio server")
    from .catalog import add_root_flags

    add_root_flags(serve)
    keys = ("claude-code", "codex", "grok", "opencode", "gemini", "cursor",
            "windsurf", "claude-desktop", "vscode")
    for action in ("install", "uninstall"):
        sub = subs.add_parser(action, help=f"{action.capitalize()} the MCP server in coding clients")
        # argparse tests choices against [] for a variadic positional, so use a type validator.
        def client(value: str) -> str:
            if value not in keys:
                raise argparse.ArgumentTypeError(f"Unknown client {value!r}. Choose from {', '.join(keys)}")
            return value

        sub.add_argument("clients", nargs="*", type=client, metavar="CLIENT")
        sub.add_argument("--all", action="store_true", help="Use every detected client without prompting")
        sub.add_argument("--scope", choices=("user", "project"), default="user")
        sub.add_argument("--name", type=_server_name, default="datahub")
        sub.add_argument("--dry-run", action="store_true", help="Plan changes without writing")
        sub.add_argument("--json", action="store_true", help="Print a machine-readable result")
        if action == "install":
            sub.add_argument("--use-uvx", action="store_true", help="Launch the published DataHub package via uvx")
    status = subs.add_parser("status", help="Inspect client MCP configuration")
    status.add_argument("--scope", choices=("user", "project"))
    status.add_argument("--name", type=_server_name, default="datahub")
    status.add_argument("--json", action="store_true")
    snippet = subs.add_parser("json", help="Print a standard mcpServers JSON snippet")
    snippet.add_argument("--name", type=_server_name, default="datahub")
    snippet.add_argument("--use-uvx", action="store_true")
    snippet.add_argument("--copy", action="store_true")
