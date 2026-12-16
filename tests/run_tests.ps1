# Runs the tigr_dvision tests from a clean checkout. The checks compare with NumPy, OpenCV and Pillow.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\run_tests.ps1 [-Daomai <daomai.exe>] [-Python <python.exe>]
param([string]$Daomai = 'daomai', [string]$Python = '')
$modules = 'numpy, cv2, PIL'
$packages = 'numpy opencv-python-headless Pillow'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# The oracles are Python. Without -Python, take the first interpreter that has the packages.
$candidates = @($Python)
if (-not $Python) {
    $candidates = @('python', 'python3') + @(Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
}
$Python = $null
foreach ($c in $candidates) {
    try { & $c -c "import $modules" 2>$null | Out-Null; if ($LASTEXITCODE -eq 0) { $Python = $c; break } } catch { }
}
if (-not $Python) { Write-Host "FAILED: no Python with these modules: $modules (install $packages, or pass -Python <python.exe>)"; exit 1 }

$work = Join-Path ([IO.Path]::GetTempPath()) ('tigr-test-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $work | Out-Null
$fail = 0
function Step([string]$name, [scriptblock]$body) {
    Write-Host "== $name"
    $global:LASTEXITCODE = 0
    & $body
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name (exit $LASTEXITCODE)"; $script:fail++ }
}
function Build([string]$source, [string]$name, [string[]]$flags) {
    $exe = Join-Path $work "$name.exe"
    Step "build $name" { & $Daomai build $source --path . @flags -o $exe | Out-Host }
    return $exe
}

try {
    $rel = @('--release', '--strict')
    foreach ($n in 'matrix', 'template', 'correlation', 'gray8_stats', 'components', 'difference') {
        $exe = Build "tests/${n}_driver.tg" $n $rel
        Step "check_$n" { & $Python -B "tests/check_$n.py" $exe }
    }
    $simd = Build 'tests/difference_simd_driver.tg' 'difference_simd' $rel
    Step 'check_difference (SIMD)' { & $Python -B tests/check_difference.py $simd }
    foreach ($n in 'image_io', 'morphology', 'distance') {
        $exe = Build "tests/${n}_driver.tg" $n $rel
        if ($n -eq 'image_io') {
            $mem = Build "tests/${n}_driver.tg" "$n-mem" ($rel + '--mem-stats' + '--mem-debug')
            Step "check_$n" { & $Python -B "tests/check_$n.py" $exe --mem-driver $mem }
        } else {
            Step "check_$n" { & $Python -B "tests/check_$n.py" $exe }
        }
    }
    $canny = Build 'tests/canny_driver.tg' 'canny' ($rel + '--mem-debug' + '--mem-stats')
    Step 'check_canny' { & $Python -B tests/check_canny.py $canny --memory }
    $background = Build 'tests/background_driver.tg' 'background' ($rel + '--mem-debug' + '--mem-stats')
    Step 'check_background' { & $Python -B tests/check_background.py $background --memory }
    $resize = Build 'tests/resize_driver.tg' 'resize' ($rel + '--mem-stats')
    Step 'check_resize' { & $Python -B tests/check_resize.py $resize --memory }
    foreach ($n in 'resize_packed_driver', 'components_portable', 'difference_portable') {
        $exe = Build "tests/$n.tg" $n $rel
        Step $n { & $exe }
    }
} finally {
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
if ($fail) { Write-Host "$fail step(s) failed"; exit 1 }
Write-Host 'tigr_dvision: all tests passed'
exit 0
