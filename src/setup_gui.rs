use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const SETUP_GUI_PS1: &str = r#"
$ConfigPath = $env:LLAMA_SETUP_CONFIG
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$defaultModel = ''
$defaultMode = 'server'
$defaultPort = 8080
$defaultNgl = 20
$defaultCtx = 2048
$defaultMaxTokens = 256
$defaultTemp = '0.8'

if (Test-Path $ConfigPath) {
    try {
        $existing = Get-Content $ConfigPath -Raw | ConvertFrom-Json
        if ($existing.model_path) { $defaultModel = $existing.model_path }
        if ($existing.mode) { $defaultMode = $existing.mode }
        if ($existing.port) { $defaultPort = [int]$existing.port }
        if ($null -ne $existing.n_gpu_layers) { $defaultNgl = [int]$existing.n_gpu_layers }
        if ($existing.n_ctx) { $defaultCtx = [int]$existing.n_ctx }
        if ($existing.max_tokens) { $defaultMaxTokens = [int]$existing.max_tokens }
        if ($null -ne $existing.temp) { $defaultTemp = "$($existing.temp)" }
    } catch {}
}

$exeDir = Split-Path -Parent $ConfigPath
if ([string]::IsNullOrWhiteSpace($defaultModel)) {
    $firstModel = @(
        Get-ChildItem -Path (Join-Path $exeDir 'models') -Filter '*.gguf' -File -ErrorAction SilentlyContinue
        Get-ChildItem -Path (Join-Path (Split-Path -Parent $exeDir) 'models') -Filter '*.gguf' -File -ErrorAction SilentlyContinue
    ) | Select-Object -First 1
    if ($firstModel) { $defaultModel = $firstModel.FullName }
}

$form = New-Object System.Windows.Forms.Form
$form.Text = 'llama-rs-cuda Setup'
$form.Size = New-Object System.Drawing.Size(560, 360)
$form.StartPosition = 'CenterScreen'
$form.FormBorderStyle = 'FixedDialog'
$form.MaximizeBox = $false
$form.TopMost = $true

$lblTitle = New-Object System.Windows.Forms.Label
$lblTitle.Text = 'Configure your GGUF model and runtime settings'
$lblTitle.Font = New-Object System.Drawing.Font('Segoe UI', 10, [System.Drawing.FontStyle]::Bold)
$lblTitle.Location = New-Object System.Drawing.Point(18, 15)
$lblTitle.Size = New-Object System.Drawing.Size(500, 24)
$form.Controls.Add($lblTitle)

$lblModel = New-Object System.Windows.Forms.Label
$lblModel.Text = 'GGUF Model File:'
$lblModel.Location = New-Object System.Drawing.Point(18, 52)
$lblModel.Size = New-Object System.Drawing.Size(130, 20)
$form.Controls.Add($lblModel)

$txtModel = New-Object System.Windows.Forms.TextBox
$txtModel.Text = $defaultModel
$txtModel.Location = New-Object System.Drawing.Point(155, 50)
$txtModel.Size = New-Object System.Drawing.Size(290, 23)
$form.Controls.Add($txtModel)

$btnBrowse = New-Object System.Windows.Forms.Button
$btnBrowse.Text = 'Browse...'
$btnBrowse.Location = New-Object System.Drawing.Point(452, 49)
$btnBrowse.Size = New-Object System.Drawing.Size(80, 25)
$btnBrowse.Add_Click({
    $dlg = New-Object System.Windows.Forms.OpenFileDialog
    $dlg.Filter = 'GGUF Models (*.gguf)|*.gguf|All files (*.*)|*.*'
    if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
        $txtModel.Text = $dlg.FileName
    }
})
$form.Controls.Add($btnBrowse)

$lblMode = New-Object System.Windows.Forms.Label
$lblMode.Text = 'Startup Mode:'
$lblMode.Location = New-Object System.Drawing.Point(18, 92)
$lblMode.Size = New-Object System.Drawing.Size(130, 20)
$form.Controls.Add($lblMode)

$cmbMode = New-Object System.Windows.Forms.ComboBox
$cmbMode.DropDownStyle = 'DropDownList'
[void]$cmbMode.Items.Add('Headless OpenAI Server (OpenClaw)')
[void]$cmbMode.Items.Add('Interactive Chat CLI')
$cmbMode.SelectedIndex = if ($defaultMode -eq 'interactive') { 1 } else { 0 }
$cmbMode.Location = New-Object System.Drawing.Point(155, 90)
$cmbMode.Size = New-Object System.Drawing.Size(220, 23)
$form.Controls.Add($cmbMode)

$lblPort = New-Object System.Windows.Forms.Label
$lblPort.Text = 'Port:'
$lblPort.Location = New-Object System.Drawing.Point(390, 92)
$lblPort.Size = New-Object System.Drawing.Size(40, 20)
$form.Controls.Add($lblPort)

$numPort = New-Object System.Windows.Forms.NumericUpDown
$numPort.Minimum = 1
$numPort.Maximum = 65535
$numPort.Value = $defaultPort
$numPort.Location = New-Object System.Drawing.Point(435, 90)
$numPort.Size = New-Object System.Drawing.Size(97, 23)
$numPort.Enabled = ($cmbMode.SelectedIndex -eq 0)
$form.Controls.Add($numPort)

$cmbMode.Add_SelectedIndexChanged({
    $numPort.Enabled = ($cmbMode.SelectedIndex -eq 0)
})

$lblNgl = New-Object System.Windows.Forms.Label
$lblNgl.Text = 'GPU Layers (--ngl):'
$lblNgl.Location = New-Object System.Drawing.Point(18, 132)
$lblNgl.Size = New-Object System.Drawing.Size(130, 20)
$form.Controls.Add($lblNgl)

$numNgl = New-Object System.Windows.Forms.NumericUpDown
$numNgl.Minimum = 0
$numNgl.Maximum = 256
$numNgl.Value = $defaultNgl
$numNgl.Location = New-Object System.Drawing.Point(155, 130)
$numNgl.Size = New-Object System.Drawing.Size(100, 23)
$form.Controls.Add($numNgl)

$lblCtx = New-Object System.Windows.Forms.Label
$lblCtx.Text = 'Context Size (--ctx):'
$lblCtx.Location = New-Object System.Drawing.Point(280, 132)
$lblCtx.Size = New-Object System.Drawing.Size(120, 20)
$form.Controls.Add($lblCtx)

$numCtx = New-Object System.Windows.Forms.NumericUpDown
$numCtx.Minimum = 128
$numCtx.Maximum = 131072
$numCtx.Increment = 256
$numCtx.Value = $defaultCtx
$numCtx.Location = New-Object System.Drawing.Point(410, 130)
$numCtx.Size = New-Object System.Drawing.Size(122, 23)
$form.Controls.Add($numCtx)

$lblMaxTok = New-Object System.Windows.Forms.Label
$lblMaxTok.Text = 'Max Tokens (-n):'
$lblMaxTok.Location = New-Object System.Drawing.Point(18, 172)
$lblMaxTok.Size = New-Object System.Drawing.Size(130, 20)
$form.Controls.Add($lblMaxTok)

$numMaxTok = New-Object System.Windows.Forms.NumericUpDown
$numMaxTok.Minimum = 1
$numMaxTok.Maximum = 32768
$numMaxTok.Value = $defaultMaxTokens
$numMaxTok.Location = New-Object System.Drawing.Point(155, 170)
$numMaxTok.Size = New-Object System.Drawing.Size(100, 23)
$form.Controls.Add($numMaxTok)

$lblTemp = New-Object System.Windows.Forms.Label
$lblTemp.Text = 'Temperature:'
$lblTemp.Location = New-Object System.Drawing.Point(280, 172)
$lblTemp.Size = New-Object System.Drawing.Size(120, 20)
$form.Controls.Add($lblTemp)

$txtTemp = New-Object System.Windows.Forms.TextBox
$txtTemp.Text = $defaultTemp
$txtTemp.Location = New-Object System.Drawing.Point(410, 170)
$txtTemp.Size = New-Object System.Drawing.Size(122, 23)
$form.Controls.Add($txtTemp)

$saved = $false

$btnSave = New-Object System.Windows.Forms.Button
$btnSave.Text = 'Save & Start'
$btnSave.Location = New-Object System.Drawing.Point(325, 265)
$btnSave.Size = New-Object System.Drawing.Size(110, 32)
$form.Controls.Add($btnSave)

$btnCancel = New-Object System.Windows.Forms.Button
$btnCancel.Text = 'Cancel'
$btnCancel.Location = New-Object System.Drawing.Point(442, 265)
$btnCancel.Size = New-Object System.Drawing.Size(90, 32)
$btnCancel.Add_Click({ $form.Close() })
$form.Controls.Add($btnCancel)

$btnSave.Add_Click({
    $modelFile = $txtModel.Text.Trim()
    if ([string]::IsNullOrWhiteSpace($modelFile) -or (-not (Test-Path $modelFile))) {
        [System.Windows.Forms.MessageBox]::Show('Please select a valid .gguf model file.', 'Invalid Model Path', 'OK', 'Warning') | Out-Null
        return
    }
    $tempVal = 0.8
    if (-not [double]::TryParse($txtTemp.Text.Trim(), [ref]$tempVal)) {
        [System.Windows.Forms.MessageBox]::Show('Please enter a valid number for Temperature.', 'Invalid Temperature', 'OK', 'Warning') | Out-Null
        return
    }
    $cfgObj = [ordered]@{
        model_path   = $modelFile
        mode         = if ($cmbMode.SelectedIndex -eq 0) { 'server' } else { 'interactive' }
        port         = [int]$numPort.Value
        n_gpu_layers = [int]$numNgl.Value
        n_ctx        = [int]$numCtx.Value
        max_tokens   = [int]$numMaxTok.Value
        temp         = $tempVal
    }
    $json = $cfgObj | ConvertTo-Json
    $targetCfg = if (-not [string]::IsNullOrWhiteSpace($env:LLAMA_SETUP_CONFIG)) { $env:LLAMA_SETUP_CONFIG } else { $ConfigPath }
    [System.IO.File]::WriteAllText($targetCfg, $json, (New-Object System.Text.UTF8Encoding($false)))
    $script:saved = $true
    $form.Close()
})

[void]$form.ShowDialog()
if ($saved) { exit 0 } else { exit 2 }
"#;

pub fn run_setup_gui(config_path: &Path) -> Result<bool, String> {
    let mut cmd = Command::new("powershell.exe");
    cmd.args([
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-WindowStyle",
        "Hidden",
        "-Command",
        "-",
    ])
    .env("LLAMA_SETUP_CONFIG", config_path.as_os_str())
    .stdin(Stdio::piped());

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch setup GUI: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(SETUP_GUI_PS1.as_bytes())
            .map_err(|e| format!("failed to write setup GUI script: {e}"))?;
    }

    let status = child
        .wait()
        .map_err(|e| format!("setup GUI failed: {e}"))?;

    match status.code() {
        Some(0) => Ok(true),
        Some(2) => Ok(false),
        other => Err(format!("setup GUI exited with status {other:?}")),
    }
}

pub fn spawn_headless(exe: &Path, args: &[&str], log_dir: &Path) -> std::io::Result<()> {
    let out_file = File::create(log_dir.join("server.log"))?;
    let err_file = File::create(log_dir.join("server.err.log"))?;

    let mut cmd = Command::new(exe);
    cmd.args(args)
        .current_dir(log_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(err_file));

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    cmd.spawn()?;
    Ok(())
}
