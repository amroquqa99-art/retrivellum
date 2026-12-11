"""Fork-only validation of native PowerShell command completion."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_WINDOWS_SMOKE = r"""
$ErrorActionPreference = 'Stop'
if (-not $IsWindows) { throw 'Expected Windows' }
$exe = Get-Item -LiteralPath $env:RETRIVELLUM_VALIDATION_EXE
$env:PATH = "$($exe.DirectoryName);$env:PATH"
if ((Get-Command retrivellum -CommandType Application).Path -ne $exe.FullName) {
    throw 'PowerShell resolved a different executable'
}
$line = 'retrivellum dat'
$before = (TabExpansion2 -inputScript $line -cursorColumn $line.Length).CompletionMatches
if ($before.CompletionText -contains 'dataset') { throw 'Fixture not clean' }
$completion = (& $exe.FullName --show-completion | Out-String)
if ($LASTEXITCODE -ne 0 -or $completion -notmatch 'Register-ArgumentCompleter[^\r\n]*-Native') {
    throw 'Candidate did not emit a native PowerShell completer'
}
. ([scriptblock]::Create($completion))
$after = (TabExpansion2 -inputScript $line -cursorColumn $line.Length).CompletionMatches
if ($after.CompletionText -notcontains 'dataset') {
    throw "dat did not complete to dataset: $($after.CompletionText -join ', ')"
}
'Windows PowerShell completion: dat -> dataset'
"""


@pytest.mark.skipif(sys.platform != "win32", reason="requires native Windows PowerShell")
def test_native_windows_powershell_completes_dataset(tmp_path: Path) -> None:
    exe = Path(sys.executable).with_name("retrivellum.exe")
    assert exe.is_file(), f"Missing installed CLI: {exe}"
    result = subprocess.run(
        ["pwsh", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_SMOKE],
        cwd=tmp_path,
        env={**os.environ, "RETRIVELLUM_VALIDATION_EXE": str(exe)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Windows PowerShell completion: dat -> dataset" in result.stdout
