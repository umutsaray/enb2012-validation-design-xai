"""Run from the unpacked archive with a local UCI workbook."""
from pathlib import Path
import subprocess
import sys

code = Path(__file__).resolve().parent / 'code'
data = Path(sys.argv[1]).resolve(strict=True)
with (code / 'stderr.txt').open('w', encoding='utf8') as log:
    for script in ['run_analysis.py', 'explain_mlp.py', 'make_figures.py']:
        process = subprocess.run([sys.executable, '-X', 'utf8', code/script, data],
                                 stderr=subprocess.PIPE, encoding='utf8')
        for line in process.stderr.splitlines():
            if 'Warning:' in line:
                print(line.split(': ')[-2].split(':')[-1], line.split(': ',1)[-1], file=log)
        if process.returncode:
            sys.exit(process.stderr)
subprocess.run([sys.executable, '-X', 'utf8', code/'export.py'], check=True)
